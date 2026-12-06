use athanor_ir::model::ArchitectureKind;
use athanor_ir::plan::{ContextBucket, build_decode_plan};
use athanor_ir::vram::{HardwareProbe, SyntheticHardwareProbe};
use athanor_runtime::LoadedModel;
use athanor_runtime::backend::{CpuReferenceBackend, DecodeBackend, StepArgs};
use athanor_runtime::engine::build_synthetic_gguf_bytes;
use athanor_quant::checkpoint::GgufArchive;
use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};

struct CountingAllocator;

static ALLOC_COUNT: AtomicUsize = AtomicUsize::new(0);
static REALLOC_COUNT: AtomicUsize = AtomicUsize::new(0);
static ALLOC_GUARD: Mutex<()> = Mutex::new(());

// SAFETY: delegates all allocation operations directly to std::alloc::System after incrementing atomic counters.
unsafe impl GlobalAlloc for CountingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        ALLOC_COUNT.fetch_add(1, Ordering::Relaxed);
        // SAFETY: forwarded to System allocator with caller-supplied layout.
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        // SAFETY: ptr and layout came from System allocator via this GlobalAlloc.
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        ALLOC_COUNT.fetch_add(1, Ordering::Relaxed);
        // SAFETY: forwarded to System allocator with caller-supplied layout.
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        REALLOC_COUNT.fetch_add(1, Ordering::Relaxed);
        // SAFETY: ptr, layout, and new_size forwarded to System allocator.
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

#[global_allocator]
static GLOBAL: CountingAllocator = CountingAllocator;

fn reset_alloc_counters() {
    ALLOC_COUNT.store(0, Ordering::SeqCst);
    REALLOC_COUNT.store(0, Ordering::SeqCst);
}

fn read_alloc_counters() -> (usize, usize) {
    (
        ALLOC_COUNT.load(Ordering::SeqCst),
        REALLOC_COUNT.load(Ordering::SeqCst),
    )
}

#[test]
fn zero_alloc_steady_state_decode() {
    let _lock = ALLOC_GUARD.lock().unwrap();
    let hw = SyntheticHardwareProbe::with_single_card(0, 16, (0, 0))
        .probe()
        .unwrap();

    for arch in [
        ArchitectureKind::DenseTransformer,
        ArchitectureKind::MixtureOfExperts,
        ArchitectureKind::HybridAttentionGdn,
    ] {
        let mut model = LoadedModel::synthetic_tiny(arch, &hw).unwrap();
        let vocab = model.config().vocab_size as usize;
        let prompt = [1u32, 12, 34, 56, 78];
        let prefill_res = model.prefill(0, &prompt).unwrap();

        let mut logits = vec![0.0f32; vocab];
        let (mut tok, _) = model
            .decode_step_into(0, prefill_res.next_token, &mut logits)
            .unwrap();

        reset_alloc_counters();
        for _ in 0..20 {
            let (next_tok, _) = model.decode_step_into(0, tok, &mut logits).unwrap();
            tok = next_tok;
        }
        let (allocs, reallocs) = read_alloc_counters();
        assert_eq!(
            (allocs, reallocs),
            (0, 0),
            "LoadedModel::decode_step_into allocated for {arch:?}: allocs={allocs}, reallocs={reallocs}"
        );
    }

    let cfg = athanor_ir::model::ModelConfig::tiny_hybrid_gdn();
    let bytes = build_synthetic_gguf_bytes(&cfg, 0x1234_5678).unwrap();
    let gguf = GgufArchive::from_bytes(bytes).unwrap();
    let mut backend = CpuReferenceBackend::from_tensor_source(&gguf, cfg.clone(), 4, 64, 32).unwrap();
    let plan = build_decode_plan(&cfg, 1, 4, 8);
    backend.prepare_plan(&plan).unwrap();

    let slots = [0i32];
    let mut out_tok = [0i32];
    let init_ids = [1i32];
    let init_pos = [0i32];
    let warm_args = StepArgs {
        batch_size: 1,
        bucket: ContextBucket::K2,
        slots: &slots,
        reuse_device_loopback: false,
        host_input_ids: &init_ids,
        host_positions: &init_pos,
    };
    backend.step(&plan, &warm_args, &mut out_tok).unwrap();

    let loopback_args = StepArgs {
        batch_size: 1,
        bucket: ContextBucket::K2,
        slots: &slots,
        reuse_device_loopback: true,
        host_input_ids: &[],
        host_positions: &[],
    };
    reset_alloc_counters();
    for _ in 0..20 {
        backend.step(&plan, &loopback_args, &mut out_tok).unwrap();
    }
    let (allocs, reallocs) = read_alloc_counters();
    assert_eq!(
        (allocs, reallocs),
        (0, 0),
        "CpuReferenceBackend::step allocated: allocs={allocs}, reallocs={reallocs}"
    );
}
