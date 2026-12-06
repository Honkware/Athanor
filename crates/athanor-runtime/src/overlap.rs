use crate::engine::RuntimeError;
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};

pub const RING_SLOTS: usize = 2;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum StreamKind {
    Meta,
    Compute,
    Transfer,
}

impl StreamKind {
    pub const fn index(self) -> usize {
        match self {
            Self::Meta => 0,
            Self::Compute => 1,
            Self::Transfer => 2,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum OverlapEventKind {
    VerifyFoldDone,
    SlotZeroDone,
    ComputeDone,
    TransferDone,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct EventHandle {
    pub slot: usize,
    pub kind: OverlapEventKind,
    pub seq: u64,
    pub node_id: usize,
}

pub trait OverlapBackend {
    fn backend_name(&self) -> &'static str;

    fn record_event(
        &mut self,
        stream: StreamKind,
        slot: usize,
        kind: OverlapEventKind,
    ) -> Result<EventHandle, RuntimeError>;

    fn wait_event(&mut self, stream: StreamKind, event: EventHandle) -> Result<(), RuntimeError>;

    fn submit_kernel(
        &mut self,
        stream: StreamKind,
        slot: usize,
        op: &str,
        reads: &[&str],
        writes: &[&str],
    ) -> Result<usize, RuntimeError>;

    fn submit_transfer(
        &mut self,
        slot: usize,
        label: &str,
        reads: &[&str],
        writes: &[&str],
    ) -> Result<usize, RuntimeError>;

    fn submit_eos_free(
        &mut self,
        stream: StreamKind,
        slot: usize,
        seq_slot: u32,
        extra_reads: &[&str],
    ) -> Result<usize, RuntimeError>;

    fn synchronize_stream(&mut self, stream: StreamKind) -> Result<(), RuntimeError>;

    fn synchronize_all(&mut self) -> Result<(), RuntimeError>;
}

#[derive(Debug, Default)]
pub struct CpuSyncOverlapBackend {
    next_seq: u64,
    next_node: usize,
    recorded_events: Vec<EventHandle>,
    completed_ops: usize,
    active_eos_freed: HashSet<u32>,
}

impl CpuSyncOverlapBackend {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn completed_ops(&self) -> usize {
        self.completed_ops
    }

    pub fn mark_sequence_allocated(&mut self, seq_slot: u32) {
        self.active_eos_freed.remove(&seq_slot);
    }
}

impl OverlapBackend for CpuSyncOverlapBackend {
    fn backend_name(&self) -> &'static str {
        "cpu-sync-overlap"
    }

    fn record_event(
        &mut self,
        _stream: StreamKind,
        slot: usize,
        kind: OverlapEventKind,
    ) -> Result<EventHandle, RuntimeError> {
        let masked_slot = slot & 1;
        self.next_seq += 1;
        let node_id = self.next_node;
        self.next_node += 1;
        let handle = EventHandle {
            slot: masked_slot,
            kind,
            seq: self.next_seq,
            node_id,
        };
        self.recorded_events.push(handle);
        Ok(handle)
    }

    fn wait_event(&mut self, _stream: StreamKind, event: EventHandle) -> Result<(), RuntimeError> {
        if !self.recorded_events.contains(&event) {
            return Err(RuntimeError::CausalHazard(format!(
                "wait_event on unknown event seq={}",
                event.seq
            )));
        }
        Ok(())
    }

    fn submit_kernel(
        &mut self,
        _stream: StreamKind,
        _slot: usize,
        _op: &str,
        _reads: &[&str],
        _writes: &[&str],
    ) -> Result<usize, RuntimeError> {
        let id = self.next_node;
        self.next_node += 1;
        self.completed_ops += 1;
        Ok(id)
    }

    fn submit_transfer(
        &mut self,
        _slot: usize,
        _label: &str,
        _reads: &[&str],
        _writes: &[&str],
    ) -> Result<usize, RuntimeError> {
        let id = self.next_node;
        self.next_node += 1;
        self.completed_ops += 1;
        Ok(id)
    }

    fn submit_eos_free(
        &mut self,
        _stream: StreamKind,
        _slot: usize,
        seq_slot: u32,
        _extra_reads: &[&str],
    ) -> Result<usize, RuntimeError> {
        if !self.active_eos_freed.insert(seq_slot) {
            return Err(RuntimeError::CausalHazard(format!(
                "double-free detected on sequence slot {seq_slot}"
            )));
        }
        let id = self.next_node;
        self.next_node += 1;
        self.completed_ops += 1;
        Ok(id)
    }

    fn synchronize_stream(&mut self, _stream: StreamKind) -> Result<(), RuntimeError> {
        Ok(())
    }

    fn synchronize_all(&mut self) -> Result<(), RuntimeError> {
        Ok(())
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EdgeKind {
    SameStream,
    EventSync,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CausalEdge {
    pub from: usize,
    pub to: usize,
    pub kind: EdgeKind,
}

#[derive(Clone, Debug)]
pub struct DagNode {
    pub id: usize,
    pub stream: StreamKind,
    pub slot: usize,
    pub label: String,
    pub reads: Vec<String>,
    pub writes: Vec<String>,
    pub eos_free_slot: Option<u32>,
    pub eos_alloc_slot: Option<u32>,
}

/// Records all causal edges across meta, compute, and transfer streams to detect hazards and double-frees.
#[derive(Debug, Default)]
pub struct CausalDagMockBackend {
    nodes: Vec<DagNode>,
    edges: Vec<CausalEdge>,
    last_on_stream: [Option<usize>; 3],
    events: HashMap<u64, EventHandle>,
    next_seq: u64,
}

impl CausalDagMockBackend {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn nodes(&self) -> &[DagNode] {
        &self.nodes
    }

    pub fn edges(&self) -> &[CausalEdge] {
        &self.edges
    }

    pub fn mark_sequence_allocated(&mut self, stream: StreamKind, slot: usize, seq_slot: u32) {
        let id = self.push_node(
            stream,
            slot & 1,
            format!("alloc_seq:{seq_slot}"),
            Vec::new(),
            vec![format!("seq_slot:{seq_slot}")],
            None,
            Some(seq_slot),
        );
        let _ = id;
    }

    #[allow(clippy::too_many_arguments)]
    fn push_node(
        &mut self,
        stream: StreamKind,
        slot: usize,
        label: String,
        reads: Vec<String>,
        writes: Vec<String>,
        eos_free_slot: Option<u32>,
        eos_alloc_slot: Option<u32>,
    ) -> usize {
        let id = self.nodes.len();
        if let Some(prev) = self.last_on_stream[stream.index()] {
            self.edges.push(CausalEdge {
                from: prev,
                to: id,
                kind: EdgeKind::SameStream,
            });
        }
        self.last_on_stream[stream.index()] = Some(id);
        self.nodes.push(DagNode {
            id,
            stream,
            slot,
            label,
            reads,
            writes,
            eos_free_slot,
            eos_alloc_slot,
        });
        id
    }

    fn compute_ancestor_bits(&self) -> Vec<Vec<u64>> {
        let n = self.nodes.len();
        let words = n.div_ceil(64).max(1);
        let mut reach = vec![vec![0u64; words]; n];
        for edge in &self.edges {
            let (u, v) = (edge.from, edge.to);
            if u >= v || v >= n {
                continue;
            }
            for w in 0..words {
                let bits = reach[u][w];
                reach[v][w] |= bits;
            }
            reach[v][u / 64] |= 1u64 << (u % 64);
        }
        reach
    }

    pub fn is_happens_before(&self, a: usize, b: usize) -> bool {
        if a >= b || b >= self.nodes.len() {
            return false;
        }
        let reach = self.compute_ancestor_bits();
        ((reach[b][a / 64] >> (a % 64)) & 1) == 1
    }

    pub fn verify_no_hazards(&self) -> Result<(), RuntimeError> {
        let n = self.nodes.len();
        for edge in &self.edges {
            if edge.from >= edge.to {
                return Err(RuntimeError::CausalHazard(format!(
                    "cycle or backward edge {} -> {}",
                    edge.from, edge.to
                )));
            }
        }
        let reach = self.compute_ancestor_bits();
        let ordered = |a: usize, b: usize| -> bool {
            if a < b {
                ((reach[b][a / 64] >> (a % 64)) & 1) == 1
            } else if b < a {
                ((reach[a][b / 64] >> (b % 64)) & 1) == 1
            } else {
                true
            }
        };

        // Check RAW / WAW / WAR hazards across all node pairs.
        for a in 0..n {
            for b in (a + 1)..n {
                let na = &self.nodes[a];
                let nb = &self.nodes[b];
                let mut conflict: Option<&str> = None;
                for w in &na.writes {
                    if nb.writes.contains(w) || nb.reads.contains(w) {
                        conflict = Some(w.as_str());
                        break;
                    }
                }
                if conflict.is_none() {
                    for r in &na.reads {
                        if nb.writes.contains(r) {
                            conflict = Some(r.as_str());
                            break;
                        }
                    }
                }
                if let Some(res) = conflict
                    && !ordered(a, b)
                {
                    return Err(RuntimeError::CausalHazard(format!(
                        "unordered access on resource {:?} between node {} ({:?}:{}) and node {} ({:?}:{})",
                        res, a, na.stream, na.label, b, nb.stream, nb.label
                    )));
                }
            }
        }

        // Check EOS double-free: two frees of the same seq_slot require an intervening alloc_seq.
        let mut last_free: HashMap<u32, usize> = HashMap::new();
        for node in &self.nodes {
            if let Some(seq_slot) = node.eos_alloc_slot {
                last_free.remove(&seq_slot);
            }
            if let Some(seq_slot) = node.eos_free_slot
                && let Some(prev_free) = last_free.insert(seq_slot, node.id)
            {
                return Err(RuntimeError::CausalHazard(format!(
                    "EOS double-free on sequence slot {seq_slot}: nodes {prev_free} and {} without reallocation",
                    node.id
                )));
            }
        }
        Ok(())
    }
}

impl OverlapBackend for CausalDagMockBackend {
    fn backend_name(&self) -> &'static str {
        "causal-dag-mock"
    }

    fn record_event(
        &mut self,
        stream: StreamKind,
        slot: usize,
        kind: OverlapEventKind,
    ) -> Result<EventHandle, RuntimeError> {
        let masked_slot = slot & 1;
        self.next_seq += 1;
        let seq = self.next_seq;
        let node_id = self.push_node(
            stream,
            masked_slot,
            format!("record:{kind:?}:slot{masked_slot}"),
            Vec::new(),
            Vec::new(),
            None,
            None,
        );
        let handle = EventHandle {
            slot: masked_slot,
            kind,
            seq,
            node_id,
        };
        self.events.insert(seq, handle);
        Ok(handle)
    }

    fn wait_event(&mut self, stream: StreamKind, event: EventHandle) -> Result<(), RuntimeError> {
        let recorded = self.events.get(&event.seq).copied().ok_or_else(|| {
            RuntimeError::CausalHazard(format!("wait_event on unknown event seq={}", event.seq))
        })?;
        let wait_id = self.push_node(
            stream,
            recorded.slot,
            format!("wait:{:?}:slot{}", recorded.kind, recorded.slot),
            Vec::new(),
            Vec::new(),
            None,
            None,
        );
        self.edges.push(CausalEdge {
            from: recorded.node_id,
            to: wait_id,
            kind: EdgeKind::EventSync,
        });
        Ok(())
    }

    fn submit_kernel(
        &mut self,
        stream: StreamKind,
        slot: usize,
        op: &str,
        reads: &[&str],
        writes: &[&str],
    ) -> Result<usize, RuntimeError> {
        let id = self.push_node(
            stream,
            slot & 1,
            op.to_string(),
            reads.iter().map(|s| (*s).to_string()).collect(),
            writes.iter().map(|s| (*s).to_string()).collect(),
            None,
            None,
        );
        Ok(id)
    }

    fn submit_transfer(
        &mut self,
        slot: usize,
        label: &str,
        reads: &[&str],
        writes: &[&str],
    ) -> Result<usize, RuntimeError> {
        let id = self.push_node(
            StreamKind::Transfer,
            slot & 1,
            label.to_string(),
            reads.iter().map(|s| (*s).to_string()).collect(),
            writes.iter().map(|s| (*s).to_string()).collect(),
            None,
            None,
        );
        Ok(id)
    }

    fn submit_eos_free(
        &mut self,
        stream: StreamKind,
        slot: usize,
        seq_slot: u32,
        extra_reads: &[&str],
    ) -> Result<usize, RuntimeError> {
        let mut reads: Vec<String> = extra_reads.iter().map(|s| (*s).to_string()).collect();
        reads.push(format!("seq_slot:{seq_slot}"));
        let id = self.push_node(
            stream,
            slot & 1,
            format!("eos_free:{seq_slot}"),
            reads,
            vec![format!("seq_slot:{seq_slot}")],
            Some(seq_slot),
            None,
        );
        Ok(id)
    }

    fn synchronize_stream(&mut self, stream: StreamKind) -> Result<(), RuntimeError> {
        let _ = stream;
        Ok(())
    }

    fn synchronize_all(&mut self) -> Result<(), RuntimeError> {
        let meta_last = self.last_on_stream[StreamKind::Meta.index()];
        let comp_last = self.last_on_stream[StreamKind::Compute.index()];
        let xfer_last = self.last_on_stream[StreamKind::Transfer.index()];
        let sync_id = self.push_node(
            StreamKind::Meta,
            0,
            "sync_all".into(),
            Vec::new(),
            Vec::new(),
            None,
            None,
        );
        for prev in [meta_last, comp_last, xfer_last].into_iter().flatten() {
            if prev < sync_id {
                self.edges.push(CausalEdge {
                    from: prev,
                    to: sync_id,
                    kind: EdgeKind::EventSync,
                });
            }
        }
        self.last_on_stream[StreamKind::Compute.index()] = Some(sync_id);
        self.last_on_stream[StreamKind::Transfer.index()] = Some(sync_id);
        Ok(())
    }
}

#[derive(Clone, Copy, Debug, Default)]
struct RingSlotEvents {
    verify_fold_done: Option<EventHandle>,
    slot_zero_done: Option<EventHandle>,
}

/// Strictly double-buffered (`slot & 1`) step ring enforcing cross-stream ordering.
pub struct StepRing<B: OverlapBackend> {
    backend: B,
    slots: [RingSlotEvents; RING_SLOTS],
}

impl<B: OverlapBackend> StepRing<B> {
    pub fn new(backend: B) -> Self {
        Self {
            backend,
            slots: [RingSlotEvents::default(); RING_SLOTS],
        }
    }

    pub const fn ring_slot(step: u64) -> usize {
        (step as usize) & 1
    }

    pub fn backend(&self) -> &B {
        &self.backend
    }

    pub fn backend_mut(&mut self) -> &mut B {
        &mut self.backend
    }

    pub fn verify_fold_done(&mut self, step: u64) -> Result<EventHandle, RuntimeError> {
        let slot = Self::ring_slot(step);
        let ev = self
            .backend
            .record_event(StreamKind::Compute, slot, OverlapEventKind::VerifyFoldDone)?;
        self.slots[slot].verify_fold_done = Some(ev);
        Ok(ev)
    }

    pub fn wait_verify_fold_done(
        &mut self,
        stream: StreamKind,
        step: u64,
    ) -> Result<(), RuntimeError> {
        let slot = Self::ring_slot(step);
        if let Some(ev) = self.slots[slot].verify_fold_done {
            self.backend.wait_event(stream, ev)?;
        }
        Ok(())
    }

    pub fn slot_zero_done(&mut self, step: u64) -> Result<EventHandle, RuntimeError> {
        let slot = Self::ring_slot(step);
        let ev = self
            .backend
            .record_event(StreamKind::Transfer, slot, OverlapEventKind::SlotZeroDone)?;
        self.slots[slot].slot_zero_done = Some(ev);
        Ok(ev)
    }

    pub fn wait_slot_zero_done(
        &mut self,
        stream: StreamKind,
        step: u64,
    ) -> Result<(), RuntimeError> {
        let slot = Self::ring_slot(step);
        if let Some(ev) = self.slots[slot].slot_zero_done {
            self.backend.wait_event(stream, ev)?;
        }
        Ok(())
    }

    /// Executes one double-buffered step across meta, compute, and non-blocking transfer streams.
    pub fn run_overlapped_step(
        &mut self,
        step: u64,
        seq_slot: u32,
        eos_reached: bool,
    ) -> Result<(), RuntimeError> {
        let slot = Self::ring_slot(step);
        let frame_res = if slot == 0 { "ring[0].frame" } else { "ring[1].frame" };
        let logits_res = if slot == 0 { "ring[0].logits" } else { "ring[1].logits" };
        let seq_res = format!("seq_slot:{seq_slot}");

        // Wait for previous occupant of this ring slot (step - 2) to finish D2H transfer before overwriting.
        self.wait_slot_zero_done(StreamKind::Meta, step)?;
        self.wait_slot_zero_done(StreamKind::Compute, step)?;

        self.backend
            .submit_kernel(StreamKind::Meta, slot, "prepare_step_meta", &[], &[frame_res])?;
        let meta_ready =
            self.backend
                .record_event(StreamKind::Meta, slot, OverlapEventKind::ComputeDone)?;
        self.backend.wait_event(StreamKind::Compute, meta_ready)?;

        self.backend.submit_kernel(
            StreamKind::Compute,
            slot,
            "decode_verify_fold",
            &[frame_res],
            &[logits_res, &seq_res],
        )?;
        let fold_ev = self.verify_fold_done(step)?;

        // Transfer stream reads logits asynchronously only after verify_fold_done.
        self.backend.wait_event(StreamKind::Transfer, fold_ev)?;
        let host_out = if slot == 0 {
            "host[0].logits"
        } else {
            "host[1].logits"
        };
        self.backend
            .submit_transfer(slot, "d2h_logits", &[logits_res], &[host_out])?;
        let zero_ev = self.slot_zero_done(step)?;

        // EOS sequence retirement happens on meta_stream only after both verify_fold_done and transfer finish.
        if eos_reached {
            self.backend.wait_event(StreamKind::Meta, fold_ev)?;
            self.backend.wait_event(StreamKind::Meta, zero_ev)?;
            self.backend
                .submit_eos_free(StreamKind::Meta, slot, seq_slot, &[host_out])?;
        }

        Ok(())
    }
}
