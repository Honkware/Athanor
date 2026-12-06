use crate::checkpoint::QuantError;
use core::ffi::c_void;
use core::mem::size_of;
use serde::{Deserialize, Serialize};

pub const PACK_MAGIC: u32 = 0x4154_4850;
pub const PACK_ABI_VERSION: u32 = 1;

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PackInfo {
    pub magic: u32,
    pub abi_version: u32,
    pub struct_size: u32,
    pub kernel_count: u32,
    pub arch_mask: u32,
    pub flags: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CudaDeviceInfo {
    pub device_count: i32,
    pub major: i32,
    pub minor: i32,
    pub sm_count: i32,
    pub total_vram_bytes: u64,
    pub free_vram_bytes: u64,
    pub mem_bus_width_bits: i32,
    pub mem_clock_khz: i32,
    pub name: [u8; 64],
}

impl CudaDeviceInfo {
    pub fn device_name(&self) -> String {
        let len = self.name.iter().position(|&b| b == 0).unwrap_or(self.name.len());
        String::from_utf8_lossy(&self.name[..len]).into_owned()
    }

    pub fn theoretical_hbm_gb_s(&self) -> f64 {
        // DDR memory clock_khz * 2 (DDR) * (bus_width_bits / 8)
        let bytes_per_sec = (self.mem_clock_khz as f64) * 1000.0 * 2.0 * (self.mem_bus_width_bits as f64) / 8.0;
        bytes_per_sec / 1e9
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct CudaGraphBenchResult {
    pub eager_us_per_step: f64,
    pub graph_us_per_step: f64,
    pub nvfp4_gemv_gb_s: f64,
    pub q4k_gemv_gb_s: f64,
    pub fused_attn_us: f64,
    pub final_token: u32,
    pub final_position: i32,
    pub parity_ok: i32,
    pub reserved: i32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GpuModelConfig {
    pub num_layers: u32,
    pub vocab_size: u32,
    pub hidden_size: u32,
    pub intermediate_size: u32,
    pub num_heads: u32,
    pub num_kv_heads: u32,
    pub head_dim: u32,
    pub max_seq_len: u32,
    pub max_slots: u32,
    pub rope_neox: u32,
    pub rms_norm_eps: f32,
    pub rope_theta: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct GpuTensorDesc {
    pub data: *const c_void,
    pub byte_len: u64,
    pub rows: u32,
    pub cols: u32,
    pub format: u32,
    pub reserved: u32,
}

impl GpuTensorDesc {
    pub fn from_bytes(bytes: &[u8], rows: usize, cols: usize, format: u32) -> Self {
        Self {
            data: bytes.as_ptr().cast::<c_void>(),
            byte_len: bytes.len() as u64,
            rows: rows as u32,
            cols: cols as u32,
            format,
            reserved: 0,
        }
    }
}

const _: () = const {
    assert!(size_of::<PackInfo>() == 24);
    assert!(size_of::<CudaDeviceInfo>() == 104);
    assert!(size_of::<CudaGraphBenchResult>() == 56);
    assert!(size_of::<GpuModelConfig>() == 48);
    assert!(size_of::<GpuTensorDesc>() == 32);
};

pub type RmsNormF32Fn = unsafe extern "C" fn(
    x: *const f32,
    weight: *const f32,
    out: *mut f32,
    rows: u32,
    dim: u32,
    eps: f32,
    stream: *mut c_void,
) -> i32;

pub type ArgmaxTiledAtomicF32Fn = unsafe extern "C" fn(
    logits: *const f32,
    out_idx: *mut u32,
    scratch_u64: *mut u64,
    rows: u32,
    vocab_size: u32,
    stream: *mut c_void,
) -> i32;

pub type ArgmaxAndAdvanceF32Fn = unsafe extern "C" fn(
    logits: *const f32,
    out_idx: *mut u32,
    input_ids: *mut i32,
    positions: *mut i32,
    rows: u32,
    vocab_size: u32,
    stream: *mut c_void,
) -> i32;

pub type Nvfp4DequantCheckFn = unsafe extern "C" fn(
    blocks: *const u8,
    out: *mut f32,
    num_blocks: u32,
    stream: *mut c_void,
) -> i32;

pub type Nvfp4GemvF32Fn = unsafe extern "C" fn(
    blocks: *const u8,
    x: *const f32,
    y: *mut f32,
    rows: u32,
    cols: u32,
    stream: *mut c_void,
) -> i32;

pub type Q4kGemvF32Fn = unsafe extern "C" fn(
    blocks: *const u8,
    x: *const f32,
    y: *mut f32,
    rows: u32,
    cols: u32,
    stream: *mut c_void,
) -> i32;

pub type FusedDecodeAttnF32Fn = unsafe extern "C" fn(
    q: *const f32,
    k_new: *const f32,
    v_new: *const f32,
    k_cache: *mut f32,
    v_cache: *mut f32,
    seq_len_ptr: *mut i32,
    out: *mut f32,
    num_heads: u32,
    num_kv_heads: u32,
    head_dim: u32,
    max_seq: u32,
    window: u32,
    ring: u32,
    stream: *mut c_void,
) -> i32;

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct KernelTableV1 {
    pub abi_version: u32,
    pub struct_size: u32,
    pub rmsnorm_f32: Option<RmsNormF32Fn>,
    pub argmax_tiled_atomic_f32: Option<ArgmaxTiledAtomicF32Fn>,
    pub argmax_and_advance_f32: Option<ArgmaxAndAdvanceF32Fn>,
    pub nvfp4_dequant_check: Option<Nvfp4DequantCheckFn>,
    pub nvfp4_gemv_f32: Option<Nvfp4GemvF32Fn>,
    pub q4k_gemv_f32: Option<Q4kGemvF32Fn>,
    pub fused_decode_attn_f32: Option<FusedDecodeAttnF32Fn>,
}

#[cfg(has_cuda_pack)]
// SAFETY: symbols are exported with matching C ABI from libathanor_pack.a.
unsafe extern "C" {
    fn athanor_pack_info() -> PackInfo;
    fn athanor_cuda_device_info(device_idx: i32, out: *mut CudaDeviceInfo) -> i32;
    fn athanor_cuda_malloc(ptr: *mut *mut c_void, bytes: usize) -> i32;
    fn athanor_cuda_free(ptr: *mut c_void) -> i32;
    fn athanor_cuda_h2d(dst: *mut c_void, src: *const c_void, bytes: usize) -> i32;
    fn athanor_cuda_d2h(dst: *mut c_void, src: *const c_void, bytes: usize) -> i32;
    fn athanor_cuda_sync() -> i32;
    fn athanor_rmsnorm_f32(
        x: *const f32,
        weight: *const f32,
        out: *mut f32,
        rows: u32,
        dim: u32,
        eps: f32,
        stream: *mut c_void,
    ) -> i32;
    fn athanor_argmax_tiled_atomic_f32(
        logits: *const f32,
        out_idx: *mut u32,
        scratch_u64: *mut u64,
        rows: u32,
        vocab_size: u32,
        stream: *mut c_void,
    ) -> i32;
    fn athanor_argmax_and_advance_f32(
        logits: *const f32,
        out_idx: *mut u32,
        input_ids: *mut i32,
        positions: *mut i32,
        rows: u32,
        vocab_size: u32,
        stream: *mut c_void,
    ) -> i32;
    fn athanor_nvfp4_dequant_check(
        blocks: *const u8,
        out: *mut f32,
        num_blocks: u32,
        stream: *mut c_void,
    ) -> i32;
    fn athanor_nvfp4_gemv_f32(
        blocks: *const u8,
        x: *const f32,
        y: *mut f32,
        rows: u32,
        cols: u32,
        stream: *mut c_void,
    ) -> i32;
    fn athanor_q4k_gemv_f32(
        blocks: *const u8,
        x: *const f32,
        y: *mut f32,
        rows: u32,
        cols: u32,
        stream: *mut c_void,
    ) -> i32;
    fn athanor_fused_decode_attn_f32(
        q: *const f32,
        k_new: *const f32,
        v_new: *const f32,
        k_cache: *mut f32,
        v_cache: *mut f32,
        seq_len_ptr: *mut i32,
        out: *mut f32,
        num_heads: u32,
        num_kv_heads: u32,
        head_dim: u32,
        max_seq: u32,
        window: u32,
        ring: u32,
        stream: *mut c_void,
    ) -> i32;
    fn athanor_cuda_graph_bench(
        rows: u32,
        cols: u32,
        steps: u32,
        out: *mut CudaGraphBenchResult,
    ) -> i32;
    fn athanor_q8_0_gemv_f32(
        blocks: *const u8,
        x: *const f32,
        y: *mut f32,
        rows: u32,
        cols: u32,
        stream: *mut c_void,
    ) -> i32;
    fn athanor_q6k_gemv_f32(
        blocks: *const u8,
        x: *const f32,
        y: *mut f32,
        rows: u32,
        cols: u32,
        stream: *mut c_void,
    ) -> i32;
    fn athanor_bf16_gemv_f32(
        weights: *const u16,
        x: *const f32,
        y: *mut f32,
        rows: u32,
        cols: u32,
        stream: *mut c_void,
    ) -> i32;
    fn athanor_f16_gemv_f32(
        weights: *const u16,
        x: *const f32,
        y: *mut f32,
        rows: u32,
        cols: u32,
        stream: *mut c_void,
    ) -> i32;
    fn athanor_fused_decode_attn_splitkv_f32(
        q: *const f32,
        k_new: *const f32,
        v_new: *const f32,
        k_cache: *mut f32,
        v_cache: *mut f32,
        seq_len_ptr: *mut i32,
        out: *mut f32,
        split_scratch: *mut f32,
        num_heads: u32,
        num_kv_heads: u32,
        head_dim: u32,
        max_seq: u32,
        window: u32,
        ring: u32,
        num_splits: u32,
        advance_seq: i32,
        stream: *mut c_void,
    ) -> i32;
    fn athanor_gpu_model_create(
        cfg: *const GpuModelConfig,
        embed: *const GpuTensorDesc,
        output_norm: *const f32,
        lm_head: *const GpuTensorDesc,
        tied_lm_head: i32,
        out_handle: *mut *mut c_void,
    ) -> i32;
    fn athanor_gpu_model_upload_layer(
        handle: *mut c_void,
        layer_idx: u32,
        window: u32,
        attn_norm: *const f32,
        ffn_norm: *const f32,
        q_proj: *const GpuTensorDesc,
        k_proj: *const GpuTensorDesc,
        v_proj: *const GpuTensorDesc,
        o_proj: *const GpuTensorDesc,
        q_bias: *const f32,
        k_bias: *const f32,
        v_bias: *const f32,
        q_norm: *const f32,
        k_norm: *const f32,
        gate_proj: *const GpuTensorDesc,
        up_proj: *const GpuTensorDesc,
        down_proj: *const GpuTensorDesc,
    ) -> i32;
    fn athanor_gpu_model_reset_slot(handle: *mut c_void, slot: u32) -> i32;
    fn athanor_gpu_model_step(
        handle: *mut c_void,
        slot: u32,
        token: i32,
        pos: i32,
        use_graph: i32,
        host_logits_out: *mut f32,
        host_hidden_out: *mut f32,
        host_next_tok_out: *mut u32,
        gpu_ns_out: *mut u64,
    ) -> i32;
    fn athanor_gpu_model_decode_greedy_loop(
        handle: *mut c_void,
        slot: u32,
        first_token: i32,
        start_pos: i32,
        steps: u32,
        use_graph: i32,
        host_tokens_out: *mut u32,
        total_ms_out: *mut f64,
    ) -> i32;
    fn athanor_gpu_model_destroy(handle: *mut c_void);
}

pub fn builtin_pack_info() -> PackInfo {
    #[cfg(has_cuda_pack)]
    {
        // SAFETY: athanor_pack_info takes no arguments and returns POD PackInfo by value.
        unsafe { athanor_pack_info() }
    }
    #[cfg(not(has_cuda_pack))]
    {
        PackInfo {
            magic: PACK_MAGIC,
            abi_version: PACK_ABI_VERSION,
            struct_size: size_of::<PackInfo>() as u32,
            kernel_count: 16,
            arch_mask: 0,
            flags: 0,
        }
    }
}

pub fn kernel_table_v1() -> KernelTableV1 {
    #[cfg(has_cuda_pack)]
    {
        KernelTableV1 {
            abi_version: PACK_ABI_VERSION,
            struct_size: size_of::<KernelTableV1>() as u32,
            rmsnorm_f32: Some(athanor_rmsnorm_f32),
            argmax_tiled_atomic_f32: Some(athanor_argmax_tiled_atomic_f32),
            argmax_and_advance_f32: Some(athanor_argmax_and_advance_f32),
            nvfp4_dequant_check: Some(athanor_nvfp4_dequant_check),
            nvfp4_gemv_f32: Some(athanor_nvfp4_gemv_f32),
            q4k_gemv_f32: Some(athanor_q4k_gemv_f32),
            fused_decode_attn_f32: Some(athanor_fused_decode_attn_f32),
        }
    }
    #[cfg(not(has_cuda_pack))]
    {
        KernelTableV1 {
            abi_version: PACK_ABI_VERSION,
            struct_size: size_of::<KernelTableV1>() as u32,
            rmsnorm_f32: None,
            argmax_tiled_atomic_f32: None,
            argmax_and_advance_f32: None,
            nvfp4_dequant_check: None,
            nvfp4_gemv_f32: None,
            q4k_gemv_f32: None,
            fused_decode_attn_f32: None,
        }
    }
}

#[cfg(has_cuda_pack)]
struct DeviceGuard {
    ptr: *mut c_void,
}

#[cfg(has_cuda_pack)]
impl DeviceGuard {
    fn alloc(bytes: usize) -> Result<Self, QuantError> {
        let mut ptr: *mut c_void = core::ptr::null_mut();
        // SAFETY: ptr is valid stack out-pointer for cudaMalloc.
        let rc = unsafe { athanor_cuda_malloc(&mut ptr, bytes.max(4)) };
        if rc != 0 {
            return Err(QuantError::CodecError(format!("cudaMalloc({bytes}) failed: {rc}")));
        }
        Ok(Self { ptr })
    }

    fn copy_from_slice<T>(&self, src: &[T]) -> Result<(), QuantError> {
        let bytes = core::mem::size_of_val(src);
        if bytes == 0 {
            return Ok(());
        }
        // SAFETY: self.ptr holds at least `bytes` allocated device bytes and src is valid host slice.
        let rc = unsafe { athanor_cuda_h2d(self.ptr, src.as_ptr().cast::<c_void>(), bytes) };
        if rc != 0 {
            return Err(QuantError::CodecError(format!("cudaMemcpy H2D failed: {rc}")));
        }
        Ok(())
    }

    fn copy_to_slice<T>(&self, dst: &mut [T]) -> Result<(), QuantError> {
        let bytes = core::mem::size_of_val(dst);
        if bytes == 0 {
            return Ok(());
        }
        // SAFETY: self.ptr holds at least `bytes` allocated device bytes and dst is valid mut host slice.
        let rc = unsafe { athanor_cuda_d2h(dst.as_mut_ptr().cast::<c_void>(), self.ptr, bytes) };
        if rc != 0 {
            return Err(QuantError::CodecError(format!("cudaMemcpy D2H failed: {rc}")));
        }
        Ok(())
    }
}

#[cfg(has_cuda_pack)]
impl Drop for DeviceGuard {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            // SAFETY: self.ptr was returned by athanor_cuda_malloc and is freed once in Drop.
            let _ = unsafe { athanor_cuda_free(self.ptr) }; // ignore: Drop cannot propagate CUDA errors.
        }
    }
}

pub fn probe_cuda_device(device_idx: i32) -> Option<CudaDeviceInfo> {
    #[cfg(has_cuda_pack)]
    {
        let mut info = CudaDeviceInfo {
            device_count: 0,
            major: 0,
            minor: 0,
            sm_count: 0,
            total_vram_bytes: 0,
            free_vram_bytes: 0,
            mem_bus_width_bits: 0,
            mem_clock_khz: 0,
            name: [0u8; 64],
        };
        // SAFETY: info is valid POD stack storage matching CudaDeviceInfo ABI.
        let rc = unsafe { athanor_cuda_device_info(device_idx, &mut info) };
        if rc == 0 && info.device_count > 0 {
            Some(info)
        } else {
            None
        }
    }
    #[cfg(not(has_cuda_pack))]
    {
        let _ = device_idx;
        None
    }
}

pub fn run_cuda_graph_bench(
    rows: u32,
    cols: u32,
    steps: u32,
) -> Option<Result<CudaGraphBenchResult, QuantError>> {
    #[cfg(has_cuda_pack)]
    {
        let mut res = CudaGraphBenchResult {
            eager_us_per_step: 0.0,
            graph_us_per_step: 0.0,
            nvfp4_gemv_gb_s: 0.0,
            q4k_gemv_gb_s: 0.0,
            fused_attn_us: 0.0,
            final_token: 0,
            final_position: 0,
            parity_ok: 0,
            reserved: 0,
        };
        // SAFETY: res is valid POD stack storage matching CudaGraphBenchResult ABI.
        let rc = unsafe { athanor_cuda_graph_bench(rows, cols, steps, &mut res) };
        if rc != 0 {
            Some(Err(QuantError::CodecError(format!("cuda_graph_bench failed: {rc}"))))
        } else {
            Some(Ok(res))
        }
    }
    #[cfg(not(has_cuda_pack))]
    {
        let _ = (rows, cols, steps);
        None
    }
}

pub fn cuda_rmsnorm_f32_host(
    x: &[f32],
    weight: &[f32],
    rows: u32,
    dim: u32,
    eps: f32,
) -> Option<Result<Vec<f32>, QuantError>> {
    #[cfg(has_cuda_pack)]
    {
        let res = (|| -> Result<Vec<f32>, QuantError> {
            let expected = (rows as usize) * (dim as usize);
            if x.len() != expected || weight.len() != dim as usize {
                return Err(QuantError::InvalidShape("rmsnorm host slice mismatch".into()));
            }
            let d_x = DeviceGuard::alloc(expected * 4)?;
            let d_w = DeviceGuard::alloc((dim as usize) * 4)?;
            let d_out = DeviceGuard::alloc(expected * 4)?;
            d_x.copy_from_slice(x)?;
            d_w.copy_from_slice(weight)?;
            // SAFETY: device pointers hold exact required element counts on stream 0.
            let rc = unsafe {
                athanor_rmsnorm_f32(
                    d_x.ptr.cast::<f32>(),
                    d_w.ptr.cast::<f32>(),
                    d_out.ptr.cast::<f32>(),
                    rows,
                    dim,
                    eps,
                    core::ptr::null_mut(),
                )
            };
            if rc != 0 {
                return Err(QuantError::CodecError(format!("rmsnorm kernel failed: {rc}")));
            }
            // SAFETY: synchronize default stream before D2H copy.
            let sync_rc = unsafe { athanor_cuda_sync() };
            if sync_rc != 0 {
                return Err(QuantError::CodecError(format!("cudaDeviceSynchronize failed: {sync_rc}")));
            }
            let mut out = vec![0.0f32; expected];
            d_out.copy_to_slice(&mut out)?;
            Ok(out)
        })();
        Some(res)
    }
    #[cfg(not(has_cuda_pack))]
    {
        let _ = (x, weight, rows, dim, eps);
        None
    }
}

pub fn cuda_argmax_f32_host(
    logits: &[f32],
    rows: u32,
    vocab_size: u32,
) -> Option<Result<Vec<u32>, QuantError>> {
    #[cfg(has_cuda_pack)]
    {
        let res = (|| -> Result<Vec<u32>, QuantError> {
            let expected = (rows as usize) * (vocab_size as usize);
            if logits.len() != expected || rows == 0 || vocab_size == 0 {
                return Err(QuantError::InvalidShape("argmax host slice mismatch".into()));
            }
            let d_logits = DeviceGuard::alloc(expected * 4)?;
            let d_out = DeviceGuard::alloc((rows as usize) * 4)?;
            let d_scratch = DeviceGuard::alloc((rows as usize) * 8)?;
            d_logits.copy_from_slice(logits)?;
            // SAFETY: device pointers hold exact required element counts on stream 0.
            let rc = unsafe {
                athanor_argmax_tiled_atomic_f32(
                    d_logits.ptr.cast::<f32>(),
                    d_out.ptr.cast::<u32>(),
                    d_scratch.ptr.cast::<u64>(),
                    rows,
                    vocab_size,
                    core::ptr::null_mut(),
                )
            };
            if rc != 0 {
                return Err(QuantError::CodecError(format!("argmax kernel failed: {rc}")));
            }
            // SAFETY: synchronize default stream before D2H copy.
            let sync_rc = unsafe { athanor_cuda_sync() };
            if sync_rc != 0 {
                return Err(QuantError::CodecError(format!("cudaDeviceSynchronize failed: {sync_rc}")));
            }
            let mut out = vec![0u32; rows as usize];
            d_out.copy_to_slice(&mut out)?;
            Ok(out)
        })();
        Some(res)
    }
    #[cfg(not(has_cuda_pack))]
    {
        let _ = (logits, rows, vocab_size);
        None
    }
}

pub fn cuda_nvfp4_dequant_host(
    blocks: &[u8],
    num_blocks: u32,
) -> Option<Result<Vec<f32>, QuantError>> {
    #[cfg(has_cuda_pack)]
    {
        let res = (|| -> Result<Vec<f32>, QuantError> {
            if blocks.len() != (num_blocks as usize) * 36 {
                return Err(QuantError::InvalidShape("nvfp4 dequant block byte len mismatch".into()));
            }
            let d_blk = DeviceGuard::alloc(blocks.len())?;
            let out_elems = (num_blocks as usize) * 64;
            let d_out = DeviceGuard::alloc(out_elems * 4)?;
            d_blk.copy_from_slice(blocks)?;
            // SAFETY: d_blk has num_blocks*36 bytes and d_out has num_blocks*64 floats.
            let rc = unsafe {
                athanor_nvfp4_dequant_check(
                    d_blk.ptr.cast::<u8>(),
                    d_out.ptr.cast::<f32>(),
                    num_blocks,
                    core::ptr::null_mut(),
                )
            };
            if rc != 0 {
                return Err(QuantError::CodecError(format!("nvfp4 dequant failed: {rc}")));
            }
            // SAFETY: synchronize default stream before D2H copy.
            let sync_rc = unsafe { athanor_cuda_sync() };
            if sync_rc != 0 {
                return Err(QuantError::CodecError(format!("cudaDeviceSynchronize failed: {sync_rc}")));
            }
            let mut out = vec![0.0f32; out_elems];
            d_out.copy_to_slice(&mut out)?;
            Ok(out)
        })();
        Some(res)
    }
    #[cfg(not(has_cuda_pack))]
    {
        let _ = (blocks, num_blocks);
        None
    }
}

pub fn cuda_nvfp4_gemv_host(
    blocks: &[u8],
    x: &[f32],
    rows: u32,
    cols: u32,
) -> Option<Result<Vec<f32>, QuantError>> {
    #[cfg(has_cuda_pack)]
    {
        let res = (|| -> Result<Vec<f32>, QuantError> {
            if !cols.is_multiple_of(64) || x.len() != cols as usize {
                return Err(QuantError::InvalidShape("nvfp4 gemv cols mismatch".into()));
            }
            let expected_bytes = (rows as usize) * (cols as usize / 64) * 36;
            if blocks.len() != expected_bytes {
                return Err(QuantError::InvalidShape("nvfp4 gemv byte len mismatch".into()));
            }
            let d_blk = DeviceGuard::alloc(blocks.len())?;
            let d_x = DeviceGuard::alloc((cols as usize) * 4)?;
            let d_y = DeviceGuard::alloc((rows as usize) * 4)?;
            d_blk.copy_from_slice(blocks)?;
            d_x.copy_from_slice(x)?;
            // SAFETY: device pointers hold exact required bytes for nvfp4 gemv.
            let rc = unsafe {
                athanor_nvfp4_gemv_f32(
                    d_blk.ptr.cast::<u8>(),
                    d_x.ptr.cast::<f32>(),
                    d_y.ptr.cast::<f32>(),
                    rows,
                    cols,
                    core::ptr::null_mut(),
                )
            };
            if rc != 0 {
                return Err(QuantError::CodecError(format!("nvfp4 gemv failed: {rc}")));
            }
            // SAFETY: synchronize default stream before D2H copy.
            let sync_rc = unsafe { athanor_cuda_sync() };
            if sync_rc != 0 {
                return Err(QuantError::CodecError(format!("cudaDeviceSynchronize failed: {sync_rc}")));
            }
            let mut y = vec![0.0f32; rows as usize];
            d_y.copy_to_slice(&mut y)?;
            Ok(y)
        })();
        Some(res)
    }
    #[cfg(not(has_cuda_pack))]
    {
        let _ = (blocks, x, rows, cols);
        None
    }
}

pub fn cuda_q4k_gemv_host(
    blocks: &[u8],
    x: &[f32],
    rows: u32,
    cols: u32,
) -> Option<Result<Vec<f32>, QuantError>> {
    #[cfg(has_cuda_pack)]
    {
        let res = (|| -> Result<Vec<f32>, QuantError> {
            if !cols.is_multiple_of(256) || x.len() != cols as usize {
                return Err(QuantError::InvalidShape("q4k gemv cols mismatch".into()));
            }
            let expected_bytes = (rows as usize) * (cols as usize / 256) * 144;
            if blocks.len() != expected_bytes {
                return Err(QuantError::InvalidShape("q4k gemv byte len mismatch".into()));
            }
            let d_blk = DeviceGuard::alloc(blocks.len())?;
            let d_x = DeviceGuard::alloc((cols as usize) * 4)?;
            let d_y = DeviceGuard::alloc((rows as usize) * 4)?;
            d_blk.copy_from_slice(blocks)?;
            d_x.copy_from_slice(x)?;
            // SAFETY: device pointers hold exact required bytes for q4k gemv.
            let rc = unsafe {
                athanor_q4k_gemv_f32(
                    d_blk.ptr.cast::<u8>(),
                    d_x.ptr.cast::<f32>(),
                    d_y.ptr.cast::<f32>(),
                    rows,
                    cols,
                    core::ptr::null_mut(),
                )
            };
            if rc != 0 {
                return Err(QuantError::CodecError(format!("q4k gemv failed: {rc}")));
            }
            // SAFETY: synchronize default stream before D2H copy.
            let sync_rc = unsafe { athanor_cuda_sync() };
            if sync_rc != 0 {
                return Err(QuantError::CodecError(format!("cudaDeviceSynchronize failed: {sync_rc}")));
            }
            let mut y = vec![0.0f32; rows as usize];
            d_y.copy_to_slice(&mut y)?;
            Ok(y)
        })();
        Some(res)
    }
    #[cfg(not(has_cuda_pack))]
    {
        let _ = (blocks, x, rows, cols);
        None
    }
}

pub fn cuda_fused_decode_attn_host(
    q: &[f32],
    k_new: &[f32],
    v_new: &[f32],
    k_cache: &mut [f32],
    v_cache: &mut [f32],
    seq_len: &mut i32,
    num_heads: u32,
    num_kv_heads: u32,
    head_dim: u32,
    max_seq: u32,
    window: u32,
    ring: u32,
) -> Option<Result<Vec<f32>, QuantError>> {
    #[cfg(has_cuda_pack)]
    {
        let res = (|| -> Result<Vec<f32>, QuantError> {
            let q_len = (num_heads as usize) * (head_dim as usize);
            let kv_new_len = (num_kv_heads as usize) * (head_dim as usize);
            let kv_cache_len = (max_seq as usize) * kv_new_len;
            if q.len() != q_len
                || k_new.len() != kv_new_len
                || v_new.len() != kv_new_len
                || k_cache.len() != kv_cache_len
                || v_cache.len() != kv_cache_len
            {
                return Err(QuantError::InvalidShape("fused_decode_attn slice mismatch".into()));
            }
            let d_q = DeviceGuard::alloc(q_len * 4)?;
            let d_kn = DeviceGuard::alloc(kv_new_len * 4)?;
            let d_vn = DeviceGuard::alloc(kv_new_len * 4)?;
            let d_kc = DeviceGuard::alloc(kv_cache_len * 4)?;
            let d_vc = DeviceGuard::alloc(kv_cache_len * 4)?;
            let d_seq = DeviceGuard::alloc(4)?;
            let d_out = DeviceGuard::alloc(q_len * 4)?;

            d_q.copy_from_slice(q)?;
            d_kn.copy_from_slice(k_new)?;
            d_vn.copy_from_slice(v_new)?;
            d_kc.copy_from_slice(k_cache)?;
            d_vc.copy_from_slice(v_cache)?;
            d_seq.copy_from_slice(core::slice::from_ref(seq_len))?;

            // SAFETY: device pointers hold exact required sizes for fused decode attention.
            let rc = unsafe {
                athanor_fused_decode_attn_f32(
                    d_q.ptr.cast::<f32>(),
                    d_kn.ptr.cast::<f32>(),
                    d_vn.ptr.cast::<f32>(),
                    d_kc.ptr.cast::<f32>(),
                    d_vc.ptr.cast::<f32>(),
                    d_seq.ptr.cast::<i32>(),
                    d_out.ptr.cast::<f32>(),
                    num_heads,
                    num_kv_heads,
                    head_dim,
                    max_seq,
                    window,
                    ring,
                    core::ptr::null_mut(),
                )
            };
            if rc != 0 {
                return Err(QuantError::CodecError(format!("fused_decode_attn failed: {rc}")));
            }
            // SAFETY: synchronize default stream before D2H copy.
            let sync_rc = unsafe { athanor_cuda_sync() };
            if sync_rc != 0 {
                return Err(QuantError::CodecError(format!("cudaDeviceSynchronize failed: {sync_rc}")));
            }
            let mut out = vec![0.0f32; q_len];
            d_out.copy_to_slice(&mut out)?;
            d_kc.copy_to_slice(k_cache)?;
            d_vc.copy_to_slice(v_cache)?;
            d_seq.copy_to_slice(core::slice::from_mut(seq_len))?;
            Ok(out)
        })();
        Some(res)
    }
    #[cfg(not(has_cuda_pack))]
    {
        let _ = (
            q,
            k_new,
            v_new,
            k_cache,
            v_cache,
            seq_len,
            num_heads,
            num_kv_heads,
            head_dim,
            max_seq,
            window,
            ring,
        );
        None
    }
}

pub fn cuda_q8_0_gemv_host(
    blocks: &[u8],
    x: &[f32],
    rows: u32,
    cols: u32,
) -> Option<Result<Vec<f32>, QuantError>> {
    #[cfg(has_cuda_pack)]
    {
        let res = (|| -> Result<Vec<f32>, QuantError> {
            if !cols.is_multiple_of(32) || x.len() != cols as usize {
                return Err(QuantError::InvalidShape("q8_0 gemv cols mismatch".into()));
            }
            let expected_bytes = (rows as usize) * (cols as usize / 32) * 34;
            if blocks.len() != expected_bytes {
                return Err(QuantError::InvalidShape("q8_0 gemv byte len mismatch".into()));
            }
            let d_blk = DeviceGuard::alloc(blocks.len())?;
            let d_x = DeviceGuard::alloc((cols as usize) * 4)?;
            let d_y = DeviceGuard::alloc((rows as usize) * 4)?;
            d_blk.copy_from_slice(blocks)?;
            d_x.copy_from_slice(x)?;
            // SAFETY: device pointers hold exact required bytes for q8_0 gemv.
            let rc = unsafe {
                athanor_q8_0_gemv_f32(
                    d_blk.ptr.cast::<u8>(),
                    d_x.ptr.cast::<f32>(),
                    d_y.ptr.cast::<f32>(),
                    rows,
                    cols,
                    core::ptr::null_mut(),
                )
            };
            if rc != 0 {
                return Err(QuantError::CodecError(format!("q8_0 gemv failed: {rc}")));
            }
            // SAFETY: synchronize default stream before D2H copy.
            let sync_rc = unsafe { athanor_cuda_sync() };
            if sync_rc != 0 {
                return Err(QuantError::CodecError(format!("cudaDeviceSynchronize failed: {sync_rc}")));
            }
            let mut y = vec![0.0f32; rows as usize];
            d_y.copy_to_slice(&mut y)?;
            Ok(y)
        })();
        Some(res)
    }
    #[cfg(not(has_cuda_pack))]
    {
        let _ = (blocks, x, rows, cols);
        None
    }
}

pub fn cuda_q6k_gemv_host(
    blocks: &[u8],
    x: &[f32],
    rows: u32,
    cols: u32,
) -> Option<Result<Vec<f32>, QuantError>> {
    #[cfg(has_cuda_pack)]
    {
        let res = (|| -> Result<Vec<f32>, QuantError> {
            if !cols.is_multiple_of(256) || x.len() != cols as usize {
                return Err(QuantError::InvalidShape("q6k gemv cols mismatch".into()));
            }
            let expected_bytes = (rows as usize) * (cols as usize / 256) * 210;
            if blocks.len() != expected_bytes {
                return Err(QuantError::InvalidShape("q6k gemv byte len mismatch".into()));
            }
            let d_blk = DeviceGuard::alloc(blocks.len())?;
            let d_x = DeviceGuard::alloc((cols as usize) * 4)?;
            let d_y = DeviceGuard::alloc((rows as usize) * 4)?;
            d_blk.copy_from_slice(blocks)?;
            d_x.copy_from_slice(x)?;
            // SAFETY: device pointers hold exact required bytes for q6k gemv.
            let rc = unsafe {
                athanor_q6k_gemv_f32(
                    d_blk.ptr.cast::<u8>(),
                    d_x.ptr.cast::<f32>(),
                    d_y.ptr.cast::<f32>(),
                    rows,
                    cols,
                    core::ptr::null_mut(),
                )
            };
            if rc != 0 {
                return Err(QuantError::CodecError(format!("q6k gemv failed: {rc}")));
            }
            // SAFETY: synchronize default stream before D2H copy.
            let sync_rc = unsafe { athanor_cuda_sync() };
            if sync_rc != 0 {
                return Err(QuantError::CodecError(format!("cudaDeviceSynchronize failed: {sync_rc}")));
            }
            let mut y = vec![0.0f32; rows as usize];
            d_y.copy_to_slice(&mut y)?;
            Ok(y)
        })();
        Some(res)
    }
    #[cfg(not(has_cuda_pack))]
    {
        let _ = (blocks, x, rows, cols);
        None
    }
}

pub fn cuda_bf16_gemv_host(
    weights_u16: &[u16],
    x: &[f32],
    rows: u32,
    cols: u32,
) -> Option<Result<Vec<f32>, QuantError>> {
    #[cfg(has_cuda_pack)]
    {
        let res = (|| -> Result<Vec<f32>, QuantError> {
            let expected = (rows as usize) * (cols as usize);
            if weights_u16.len() != expected || x.len() != cols as usize {
                return Err(QuantError::InvalidShape("bf16 gemv slice mismatch".into()));
            }
            let d_w = DeviceGuard::alloc(expected * 2)?;
            let d_x = DeviceGuard::alloc((cols as usize) * 4)?;
            let d_y = DeviceGuard::alloc((rows as usize) * 4)?;
            d_w.copy_from_slice(weights_u16)?;
            d_x.copy_from_slice(x)?;
            // SAFETY: device pointers hold exact required element counts for bf16 gemv.
            let rc = unsafe {
                athanor_bf16_gemv_f32(
                    d_w.ptr.cast::<u16>(),
                    d_x.ptr.cast::<f32>(),
                    d_y.ptr.cast::<f32>(),
                    rows,
                    cols,
                    core::ptr::null_mut(),
                )
            };
            if rc != 0 {
                return Err(QuantError::CodecError(format!("bf16 gemv failed: {rc}")));
            }
            // SAFETY: synchronize default stream before D2H copy.
            let sync_rc = unsafe { athanor_cuda_sync() };
            if sync_rc != 0 {
                return Err(QuantError::CodecError(format!("cudaDeviceSynchronize failed: {sync_rc}")));
            }
            let mut y = vec![0.0f32; rows as usize];
            d_y.copy_to_slice(&mut y)?;
            Ok(y)
        })();
        Some(res)
    }
    #[cfg(not(has_cuda_pack))]
    {
        let _ = (weights_u16, x, rows, cols);
        None
    }
}

pub fn cuda_f16_gemv_host(
    weights_u16: &[u16],
    x: &[f32],
    rows: u32,
    cols: u32,
) -> Option<Result<Vec<f32>, QuantError>> {
    #[cfg(has_cuda_pack)]
    {
        let res = (|| -> Result<Vec<f32>, QuantError> {
            let expected = (rows as usize) * (cols as usize);
            if weights_u16.len() != expected || x.len() != cols as usize {
                return Err(QuantError::InvalidShape("f16 gemv slice mismatch".into()));
            }
            let d_w = DeviceGuard::alloc(expected * 2)?;
            let d_x = DeviceGuard::alloc((cols as usize) * 4)?;
            let d_y = DeviceGuard::alloc((rows as usize) * 4)?;
            d_w.copy_from_slice(weights_u16)?;
            d_x.copy_from_slice(x)?;
            // SAFETY: device pointers hold exact required element counts for f16 gemv.
            let rc = unsafe {
                athanor_f16_gemv_f32(
                    d_w.ptr.cast::<u16>(),
                    d_x.ptr.cast::<f32>(),
                    d_y.ptr.cast::<f32>(),
                    rows,
                    cols,
                    core::ptr::null_mut(),
                )
            };
            if rc != 0 {
                return Err(QuantError::CodecError(format!("f16 gemv failed: {rc}")));
            }
            // SAFETY: synchronize default stream before D2H copy.
            let sync_rc = unsafe { athanor_cuda_sync() };
            if sync_rc != 0 {
                return Err(QuantError::CodecError(format!("cudaDeviceSynchronize failed: {sync_rc}")));
            }
            let mut y = vec![0.0f32; rows as usize];
            d_y.copy_to_slice(&mut y)?;
            Ok(y)
        })();
        Some(res)
    }
    #[cfg(not(has_cuda_pack))]
    {
        let _ = (weights_u16, x, rows, cols);
        None
    }
}

#[allow(clippy::too_many_arguments)]
pub fn cuda_splitkv_decode_attn_host(
    q: &[f32],
    k_new: &[f32],
    v_new: &[f32],
    k_cache: &mut [f32],
    v_cache: &mut [f32],
    seq_len: &mut i32,
    num_heads: u32,
    num_kv_heads: u32,
    head_dim: u32,
    max_seq: u32,
    window: u32,
    ring: u32,
    num_splits: u32,
) -> Option<Result<Vec<f32>, QuantError>> {
    #[cfg(has_cuda_pack)]
    {
        let res = (|| -> Result<Vec<f32>, QuantError> {
            let q_len = (num_heads as usize) * (head_dim as usize);
            let kv_new_len = (num_kv_heads as usize) * (head_dim as usize);
            let kv_cache_len = (max_seq as usize) * kv_new_len;
            if q.len() != q_len
                || k_new.len() != kv_new_len
                || v_new.len() != kv_new_len
                || k_cache.len() != kv_cache_len
                || v_cache.len() != kv_cache_len
            {
                return Err(QuantError::InvalidShape("splitkv_decode_attn slice mismatch".into()));
            }
            let split_len =
                (num_heads as usize) * (num_splits as usize) * (head_dim as usize + 2);
            let d_q = DeviceGuard::alloc(q_len * 4)?;
            let d_kn = DeviceGuard::alloc(kv_new_len * 4)?;
            let d_vn = DeviceGuard::alloc(kv_new_len * 4)?;
            let d_kc = DeviceGuard::alloc(kv_cache_len * 4)?;
            let d_vc = DeviceGuard::alloc(kv_cache_len * 4)?;
            let d_seq = DeviceGuard::alloc(4)?;
            let d_out = DeviceGuard::alloc(q_len * 4)?;
            let d_split = DeviceGuard::alloc(split_len * 4)?;

            d_q.copy_from_slice(q)?;
            d_kn.copy_from_slice(k_new)?;
            d_vn.copy_from_slice(v_new)?;
            d_kc.copy_from_slice(k_cache)?;
            d_vc.copy_from_slice(v_cache)?;
            d_seq.copy_from_slice(core::slice::from_ref(seq_len))?;

            // SAFETY: device pointers hold exact required sizes for splitkv decode attention.
            let rc = unsafe {
                athanor_fused_decode_attn_splitkv_f32(
                    d_q.ptr.cast::<f32>(),
                    d_kn.ptr.cast::<f32>(),
                    d_vn.ptr.cast::<f32>(),
                    d_kc.ptr.cast::<f32>(),
                    d_vc.ptr.cast::<f32>(),
                    d_seq.ptr.cast::<i32>(),
                    d_out.ptr.cast::<f32>(),
                    d_split.ptr.cast::<f32>(),
                    num_heads,
                    num_kv_heads,
                    head_dim,
                    max_seq,
                    window,
                    ring,
                    num_splits,
                    1,
                    core::ptr::null_mut(),
                )
            };
            if rc != 0 {
                return Err(QuantError::CodecError(format!("splitkv_decode_attn failed: {rc}")));
            }
            // SAFETY: synchronize default stream before D2H copy.
            let sync_rc = unsafe { athanor_cuda_sync() };
            if sync_rc != 0 {
                return Err(QuantError::CodecError(format!("cudaDeviceSynchronize failed: {sync_rc}")));
            }
            let mut out = vec![0.0f32; q_len];
            d_out.copy_to_slice(&mut out)?;
            d_kc.copy_to_slice(k_cache)?;
            d_vc.copy_to_slice(v_cache)?;
            d_seq.copy_to_slice(core::slice::from_mut(seq_len))?;
            Ok(out)
        })();
        Some(res)
    }
    #[cfg(not(has_cuda_pack))]
    {
        let _ = (
            q,
            k_new,
            v_new,
            k_cache,
            v_cache,
            seq_len,
            num_heads,
            num_kv_heads,
            head_dim,
            max_seq,
            window,
            ring,
            num_splits,
        );
        None
    }
}

pub struct GpuLayerUpload<'a> {
    pub layer_idx: u32,
    pub window: u32,
    pub attn_norm: &'a [f32],
    pub ffn_norm: &'a [f32],
    pub q_proj: GpuTensorDesc,
    pub k_proj: GpuTensorDesc,
    pub v_proj: GpuTensorDesc,
    pub o_proj: GpuTensorDesc,
    pub q_bias: Option<&'a [f32]>,
    pub k_bias: Option<&'a [f32]>,
    pub v_bias: Option<&'a [f32]>,
    pub q_norm: Option<&'a [f32]>,
    pub k_norm: Option<&'a [f32]>,
    pub gate_proj: GpuTensorDesc,
    pub up_proj: GpuTensorDesc,
    pub down_proj: GpuTensorDesc,
}

pub struct GpuModelHandle {
    #[cfg(has_cuda_pack)]
    raw: *mut c_void,
}

// SAFETY: AthanorGpuModel owns isolated device buffers and a private non-blocking stream synchronized per call.
unsafe impl Send for GpuModelHandle {}

impl GpuModelHandle {
    pub fn create(
        cfg: &GpuModelConfig,
        embed: &GpuTensorDesc,
        output_norm: &[f32],
        lm_head: Option<&GpuTensorDesc>,
        tied_lm_head: bool,
    ) -> Result<Self, QuantError> {
        #[cfg(has_cuda_pack)]
        {
            if output_norm.len() < cfg.hidden_size as usize {
                return Err(QuantError::InvalidShape("output_norm shorter than hidden_size".into()));
            }
            let mut raw: *mut c_void = core::ptr::null_mut();
            let lm_ptr = lm_head.map_or(core::ptr::null(), |d| d as *const GpuTensorDesc);
            // SAFETY: cfg, embed, output_norm, lm_ptr, and out raw pointer point to valid storage for create call.
            let rc = unsafe {
                athanor_gpu_model_create(
                    cfg as *const GpuModelConfig,
                    embed as *const GpuTensorDesc,
                    output_norm.as_ptr(),
                    lm_ptr,
                    i32::from(tied_lm_head),
                    &mut raw,
                )
            };
            if rc != 0 || raw.is_null() {
                return Err(QuantError::CodecError(format!(
                    "athanor_gpu_model_create failed: {rc}"
                )));
            }
            Ok(Self { raw })
        }
        #[cfg(not(has_cuda_pack))]
        {
            let _ = (cfg, embed, output_norm, lm_head, tied_lm_head);
            Err(QuantError::CodecError(
                "CUDA static pack not linked in this binary".into(),
            ))
        }
    }

    pub fn upload_layer(&mut self, layer: &GpuLayerUpload<'_>) -> Result<(), QuantError> {
        #[cfg(has_cuda_pack)]
        {
            // SAFETY: self.raw is a valid AthanorGpuModel handle and host slices remain valid through synchronous upload.
            let rc = unsafe {
                athanor_gpu_model_upload_layer(
                    self.raw,
                    layer.layer_idx,
                    layer.window,
                    layer.attn_norm.as_ptr(),
                    layer.ffn_norm.as_ptr(),
                    &layer.q_proj,
                    &layer.k_proj,
                    &layer.v_proj,
                    &layer.o_proj,
                    layer.q_bias.map_or(core::ptr::null(), <[f32]>::as_ptr),
                    layer.k_bias.map_or(core::ptr::null(), <[f32]>::as_ptr),
                    layer.v_bias.map_or(core::ptr::null(), <[f32]>::as_ptr),
                    layer.q_norm.map_or(core::ptr::null(), <[f32]>::as_ptr),
                    layer.k_norm.map_or(core::ptr::null(), <[f32]>::as_ptr),
                    &layer.gate_proj,
                    &layer.up_proj,
                    &layer.down_proj,
                )
            };
            if rc != 0 {
                return Err(QuantError::CodecError(format!(
                    "athanor_gpu_model_upload_layer({}) failed: {rc}",
                    layer.layer_idx
                )));
            }
            Ok(())
        }
        #[cfg(not(has_cuda_pack))]
        {
            let _ = layer;
            Err(QuantError::CodecError(
                "CUDA static pack not linked in this binary".into(),
            ))
        }
    }

    pub fn reset_slot(&mut self, slot: u32) -> Result<(), QuantError> {
        #[cfg(has_cuda_pack)]
        {
            // SAFETY: self.raw is an initialized AthanorGpuModel handle.
            let rc = unsafe { athanor_gpu_model_reset_slot(self.raw, slot) };
            if rc != 0 {
                return Err(QuantError::CodecError(format!(
                    "athanor_gpu_model_reset_slot({slot}) failed: {rc}"
                )));
            }
            Ok(())
        }
        #[cfg(not(has_cuda_pack))]
        {
            let _ = slot;
            Err(QuantError::CodecError(
                "CUDA static pack not linked in this binary".into(),
            ))
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn step(
        &mut self,
        slot: u32,
        token: i32,
        pos: i32,
        use_graph: bool,
        host_logits_out: Option<&mut [f32]>,
        host_hidden_out: Option<&mut [f32]>,
    ) -> Result<(u32, u64), QuantError> {
        #[cfg(has_cuda_pack)]
        {
            let mut next_tok = 0u32;
            let mut gpu_ns = 0u64;
            let logits_ptr =
                host_logits_out.map_or(core::ptr::null_mut(), <[f32]>::as_mut_ptr);
            let hidden_ptr =
                host_hidden_out.map_or(core::ptr::null_mut(), <[f32]>::as_mut_ptr);
            // SAFETY: self.raw is an initialized handle and optional host buffers outlive the synchronized step call.
            let rc = unsafe {
                athanor_gpu_model_step(
                    self.raw,
                    slot,
                    token,
                    pos,
                    i32::from(use_graph),
                    logits_ptr,
                    hidden_ptr,
                    &mut next_tok,
                    &mut gpu_ns,
                )
            };
            if rc != 0 {
                return Err(QuantError::CodecError(format!(
                    "athanor_gpu_model_step failed: {rc}"
                )));
            }
            Ok((next_tok, gpu_ns))
        }
        #[cfg(not(has_cuda_pack))]
        {
            let _ = (slot, token, pos, use_graph, host_logits_out, host_hidden_out);
            Err(QuantError::CodecError(
                "CUDA static pack not linked in this binary".into(),
            ))
        }
    }

    pub fn decode_greedy_loop(
        &mut self,
        slot: u32,
        first_token: i32,
        start_pos: i32,
        steps: u32,
        use_graph: bool,
    ) -> Result<(Vec<u32>, f64), QuantError> {
        #[cfg(has_cuda_pack)]
        {
            let mut tokens = vec![0u32; steps as usize];
            let mut total_ms = 0.0f64;
            // SAFETY: self.raw is initialized and `tokens` holds exact `steps` u32 elements.
            let rc = unsafe {
                athanor_gpu_model_decode_greedy_loop(
                    self.raw,
                    slot,
                    first_token,
                    start_pos,
                    steps,
                    i32::from(use_graph),
                    tokens.as_mut_ptr(),
                    &mut total_ms,
                )
            };
            if rc != 0 {
                return Err(QuantError::CodecError(format!(
                    "athanor_gpu_model_decode_greedy_loop failed: {rc}"
                )));
            }
            Ok((tokens, total_ms))
        }
        #[cfg(not(has_cuda_pack))]
        {
            let _ = (slot, first_token, start_pos, steps, use_graph);
            Err(QuantError::CodecError(
                "CUDA static pack not linked in this binary".into(),
            ))
        }
    }
}

#[cfg(has_cuda_pack)]
impl Drop for GpuModelHandle {
    fn drop(&mut self) {
        if !self.raw.is_null() {
            // SAFETY: self.raw was created by athanor_gpu_model_create and is destroyed once on Drop.
            unsafe { athanor_gpu_model_destroy(self.raw) };
            self.raw = core::ptr::null_mut();
        }
    }
}

