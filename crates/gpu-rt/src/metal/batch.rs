//! Batches: one command buffer with one concurrent compute encoder (R4); a buffer barrier goes before a dispatch that
//! reads a byte range overlapping one written since the last barrier, or writes a byte range overlapping one read or
//! written since then. Dispatches therefore behave as if run in the order encoded while disjoint slices of one buffer
//! run concurrently.
//!
//! On macOS 26+ (unless `FERRO_MTL4=0`), batches use Metal 4 (`MTL4CommandQueue`, pooled `MTL4CommandAllocator` +
//! `MTL4CommandBuffer` + `MTL4ArgumentTable` + 128 KiB bump constant ring, `barrierAfterEncoderStages`), cutting GPU
//! barrier cost ~2.1× and CPU encode cost ~2.3× with zero shader changes. Older macOS or `FERRO_MTL4=0` falls back
//! transparently to legacy Metal 3 `MTLCommandQueue` / `MTLComputeCommandEncoder`.

use std::any::Any;
use std::collections::BTreeMap;
use std::ffi::c_void;
use std::ptr::NonNull;
use std::sync::{Arc, Condvar, Mutex};
use std::time::Instant;

use block2::RcBlock;
use objc2::rc::{Retained, autoreleasepool};
use objc2::runtime::ProtocolObject;
use objc2_foundation::NSRange;
use objc2_metal::{
    MTL4ArgumentTable, MTL4ArgumentTableDescriptor, MTL4CommandAllocator, MTL4CommandBuffer,
    MTL4CommandEncoder, MTL4CommandQueue, MTL4CommitFeedback, MTL4CommitOptions,
    MTL4ComputeCommandEncoder, MTL4VisibilityOptions, MTLBarrierScope, MTLBuffer, MTLCommandBuffer,
    MTLCommandBufferStatus, MTLCommandEncoder, MTLCommandQueue, MTLComputeCommandEncoder,
    MTLDevice, MTLDispatchType, MTLEvent, MTLSize, MTLStages,
};

use crate::backend::{Arg, BatchStats, IndirectLaunch, Launch, View};
use crate::error::GpuError;

use super::MetalBackend;
use super::buffer::{MetalBuffer, Shared, shared_options};
use super::device::MetalQueue;

/// Default size of each pooled Metal 4 per-batch inline scalar/shape constant ring buffer (128 KiB).
const MTL4_CONST_RING_BYTES: usize = 128 * 1024;

#[derive(Clone, Debug)]
struct Mtl4Feedback {
    gpu_seconds: f64,
    error: Option<String>,
}

struct Mtl4Completion {
    state: Mutex<Option<Mtl4Feedback>>,
    cvar: Condvar,
}

impl Mtl4Completion {
    fn new() -> Arc<Self> {
        Arc::new(Mtl4Completion {
            state: Mutex::new(None),
            cvar: Condvar::new(),
        })
    }

    fn complete(&self, fb: Mtl4Feedback) {
        let mut g = self.state.lock().expect("mtl4 completion lock");
        *g = Some(fb);
        drop(g);
        self.cvar.notify_all();
    }

    fn wait(&self) -> Mtl4Feedback {
        let mut g = self.state.lock().expect("mtl4 completion lock");
        loop {
            if let Some(ref fb) = *g {
                return fb.clone();
            }
            g = self.cvar.wait(g).expect("mtl4 completion lock");
        }
    }

    fn is_done(&self) -> bool {
        self.state.lock().expect("mtl4 completion lock").is_some()
    }
}

/// Reusable Metal 4 encoding resources for one command buffer (pooled on `Order` after GPU completion).
struct Mtl4Frame {
    alloc: Retained<ProtocolObject<dyn MTL4CommandAllocator>>,
    cmd: Retained<ProtocolObject<dyn MTL4CommandBuffer>>,
    arg_table: Retained<ProtocolObject<dyn MTL4ArgumentTable>>,
    const_buf: Retained<ProtocolObject<dyn MTLBuffer>>,
    const_ptr: NonNull<u8>,
    const_gpu: u64,
    const_len: usize,
    const_cursor: usize,
    extra_consts: Vec<Retained<ProtocolObject<dyn MTLBuffer>>>,
    shared: Arc<Shared>,
}

// SAFETY: an `Mtl4Frame` is exclusively owned by one `MetalBatch`, `MetalTicket`, `Parked`, or pool `Mutex` at a time.
unsafe impl Send for Mtl4Frame {}

impl Mtl4Frame {
    fn new(shared: &Arc<Shared>) -> Result<Self, GpuError> {
        let alloc = shared
            .device
            .newCommandAllocator()
            .ok_or_else(|| GpuError::Unavailable("Metal 4 gave no command allocator".into()))?;
        let cmd = shared
            .device
            .newCommandBuffer()
            .ok_or_else(|| GpuError::Unavailable("Metal 4 gave no command buffer".into()))?;
        let atd = MTL4ArgumentTableDescriptor::new();
        atd.setMaxBufferBindCount(31);
        let arg_table = shared
            .device
            .newArgumentTableWithDescriptor_error(&atd)
            .map_err(|e| GpuError::Unavailable(e.localizedDescription().to_string()))?;
        let const_buf = shared
            .device
            .newBufferWithLength_options(MTL4_CONST_RING_BYTES, shared_options())
            .ok_or_else(|| GpuError::Buffer("Metal refused 128 KiB constant ring buffer".into()))?;
        let const_ptr = const_buf.contents().cast();
        let const_gpu = const_buf.gpuAddress();
        shared
            .residency
            .lock()
            .expect("residency lock")
            .add_internal(&const_buf);
        Ok(Mtl4Frame {
            alloc,
            cmd,
            arg_table,
            const_buf,
            const_ptr,
            const_gpu,
            const_len: MTL4_CONST_RING_BYTES,
            const_cursor: 0,
            extra_consts: Vec::new(),
            shared: Arc::clone(shared),
        })
    }

    fn reset_for_reuse(&mut self) {
        self.alloc.reset();
        self.const_cursor = 0;
        if !self.extra_consts.is_empty() {
            if let Ok(mut r) = self.shared.residency.lock() {
                for b in &self.extra_consts {
                    r.remove_internal(b);
                }
            }
            self.extra_consts.clear();
        }
    }

    /// Writes `data` at a 16-byte-aligned offset into the frame's constant ring and returns its GPU address.
    #[inline]
    fn push_const(&mut self, data: &[u8]) -> Result<u64, GpuError> {
        let off = (self.const_cursor + 15) & !15;
        if off + data.len() > self.const_len {
            let new_len = (self.const_len * 2).max((data.len() + 15) & !15);
            let next_buf = self
                .shared
                .device
                .newBufferWithLength_options(new_len, shared_options())
                .ok_or_else(|| {
                    GpuError::Buffer(format!(
                        "Metal refused {new_len}-byte constant ring expansion"
                    ))
                })?;
            let next_ptr = next_buf.contents().cast();
            let next_gpu = next_buf.gpuAddress();
            self.shared
                .residency
                .lock()
                .expect("residency lock")
                .add_internal(&next_buf);
            let old = std::mem::replace(&mut self.const_buf, next_buf);
            self.extra_consts.push(old);
            self.const_ptr = next_ptr;
            self.const_gpu = next_gpu;
            self.const_len = new_len;
            self.const_cursor = 0;
            return self.push_const(data);
        }
        // SAFETY: `off + data.len() <= self.const_len`; `self.const_ptr` points to this frame's exclusively-owned
        // shared buffer, which stays alive and resident until after the GPU finishes executing this command buffer.
        unsafe {
            std::ptr::copy_nonoverlapping(
                data.as_ptr(),
                self.const_ptr.as_ptr().add(off),
                data.len(),
            );
        }
        self.const_cursor = off + data.len();
        Ok(self.const_gpu + off as u64)
    }
}

impl Drop for Mtl4Frame {
    fn drop(&mut self) {
        if let Ok(mut r) = self.shared.residency.lock() {
            r.remove_internal(&self.const_buf);
            for b in &self.extra_consts {
                r.remove_internal(b);
            }
        }
    }
}

/// The order of batches on the queue: an event, pending submissions, parked tickets, and pooled Metal 4 frames.
pub(crate) struct Order {
    event: Retained<ProtocolObject<dyn MTLEvent>>,
    queue: MetalQueue,
    state: Mutex<OrderState>,
    /// Signalled whenever command buffers are handed to the GPU.
    moved: Condvar,
    /// Tickets released before they could be waited on (an earlier batch was still unsettled): their buffers, frames
    /// and leases stay here until their command buffer has run.
    parked: Mutex<Vec<Parked>>,
    /// Reusable Metal 4 frames (allocator + command buffer + argument table + constant ring).
    mtl4_pool: Mutex<Vec<Mtl4Frame>>,
}

enum ParkedCmd {
    Mtl3(Retained<ProtocolObject<dyn MTLCommandBuffer>>),
    Mtl4 {
        frame: Option<Mtl4Frame>,
        completion: Arc<Mtl4Completion>,
    },
}

struct Parked {
    cmd: ParkedCmd,
    _held: Vec<MetalBuffer>,
    _leases: Vec<Box<dyn Any + Send>>,
}

enum PendingSubmit {
    Mtl3(Retained<ProtocolObject<dyn MTLCommandBuffer>>),
    Mtl4 {
        cmd: Retained<ProtocolObject<dyn MTL4CommandBuffer>>,
        completion: Arc<Mtl4Completion>,
    },
    Mtl4SignalOnly,
}

struct OrderState {
    /// The next batch's sequence number.
    next: u64,
    /// The sequence number of the next command buffer to hand to the GPU.
    next_commit: u64,
    /// Command buffers committed (or replaced on drop) ahead of their turn.
    pending: BTreeMap<u64, PendingSubmit>,
    /// Batches begun and not yet committed or dropped, with the thread that began them.
    open: BTreeMap<u64, std::thread::ThreadId>,
}

// SAFETY: the event and queue are only used to encode waits/signals/commits, which Metal allows from any thread;
// all mutable state is guarded by mutexes.
unsafe impl Send for Order {}
// SAFETY: as above.
unsafe impl Sync for Order {}

/// Cap on uncommitted (`open + pending`) batches allowed from non-oldest threads so concurrent
/// callers sharing one `MetalBackend` can never exhaust the command-buffer pool
/// and deadlock the owner of the oldest open batch.
const MAX_UNCOMMITTED: usize = 32;

impl Order {
    pub(crate) fn new(shared: &Arc<Shared>) -> Result<Arc<Order>, GpuError> {
        let event = shared
            .device
            .newEvent()
            .ok_or_else(|| GpuError::Unavailable("the device gave no event".into()))?;
        Ok(Arc::new(Order {
            event,
            queue: shared.queue.clone(),
            state: Mutex::new(OrderState {
                next: 0,
                next_commit: 0,
                pending: BTreeMap::new(),
                open: BTreeMap::new(),
            }),
            moved: Condvar::new(),
            parked: Mutex::new(Vec::new()),
            mtl4_pool: Mutex::new(Vec::new()),
        }))
    }

    fn take(&self) -> u64 {
        let me = std::thread::current().id();
        let mut s = self.state.lock().expect("order lock");
        while s.open.len() + s.pending.len() >= MAX_UNCOMMITTED
            && s.open.first_key_value().map(|(_, t)| *t) != Some(me)
        {
            s = self.moved.wait(s).expect("order lock");
        }
        let seq = s.next;
        s.next += 1;
        s.open.insert(seq, me);
        seq
    }

    fn take_mtl4_frame(&self, shared: &Arc<Shared>) -> Result<Mtl4Frame, GpuError> {
        if let Some(mut frame) = self.mtl4_pool.lock().expect("mtl4 pool lock").pop() {
            frame.reset_for_reuse();
            return Ok(frame);
        }
        Mtl4Frame::new(shared)
    }

    fn recycle_mtl4_frame(&self, mut frame: Mtl4Frame) {
        let mut pool = self.mtl4_pool.lock().expect("mtl4 pool lock");
        if pool.len() < MAX_UNCOMMITTED {
            frame.reset_for_reuse();
            pool.push(frame);
        }
    }

    /// Hands `sub` (batch `seq`) to the GPU in begin order: now if every earlier batch is out, else when they are.
    fn submit(&self, seq: u64, sub: PendingSubmit) {
        let mut s = self.state.lock().expect("order lock");
        s.open.remove(&seq);
        s.pending.insert(seq, sub);
        loop {
            let at = s.next_commit;
            let Some(item) = s.pending.remove(&at) else {
                break;
            };
            match (&self.queue, item) {
                (MetalQueue::Mtl3(_), PendingSubmit::Mtl3(c)) => {
                    c.commit();
                }
                (MetalQueue::Mtl4(q4), PendingSubmit::Mtl4 { cmd, completion }) => {
                    q4.waitForEvent_value(&self.event, at);
                    let opts = MTL4CommitOptions::new();
                    let comp = Arc::clone(&completion);
                    let block = RcBlock::new(
                        move |fb_ptr: NonNull<ProtocolObject<dyn MTL4CommitFeedback>>| {
                            // SAFETY: Metal passes a valid `MTL4CommitFeedback` reference for the callback duration.
                            let fb = unsafe { fb_ptr.as_ref() };
                            let error = fb.error().map(|e| e.localizedDescription().to_string());
                            let gpu_seconds = (fb.GPUEndTime() - fb.GPUStartTime()).max(0.0);
                            comp.complete(Mtl4Feedback { gpu_seconds, error });
                        },
                    );
                    // SAFETY: `RcBlock::as_ptr` is a valid Objective-C block pointer matching `MTL4CommitFeedbackHandler`.
                    unsafe {
                        opts.addFeedbackHandler(RcBlock::as_ptr(&block));
                    }
                    let mut cmd_ptr = NonNull::from(&*cmd);
                    // SAFETY: `cmd_ptr` points to 1 live `MTL4CommandBuffer` for `count = 1`.
                    unsafe {
                        q4.commit_count_options(NonNull::from(&mut cmd_ptr), 1, &opts);
                    }
                    q4.signalEvent_value(&self.event, at + 1);
                }
                (MetalQueue::Mtl4(q4), PendingSubmit::Mtl4SignalOnly) => {
                    q4.waitForEvent_value(&self.event, at);
                    q4.signalEvent_value(&self.event, at + 1);
                }
                _ => unreachable!("queue kind and pending submit kind always match"),
            }
            s.next_commit += 1;
        }
        drop(s);
        self.moved.notify_all();
    }

    /// Keeps a ticket's resources until its command buffer has run.
    fn park(&self, cmd: ParkedCmd, held: Vec<MetalBuffer>, leases: Vec<Box<dyn Any + Send>>) {
        self.parked.lock().expect("park lock").push(Parked {
            cmd,
            _held: held,
            _leases: leases,
        });
    }

    /// Releases parked resources whose command buffer has completed (or failed).
    fn sweep(&self) {
        let mut done_frames: Vec<Mtl4Frame> = Vec::new();
        {
            let mut parked = self.parked.lock().expect("park lock");
            parked.retain_mut(|p| match &mut p.cmd {
                ParkedCmd::Mtl3(c) => c.status().0 < MTLCommandBufferStatus::Completed.0,
                ParkedCmd::Mtl4 { frame, completion } => {
                    if completion.is_done() {
                        if let Some(f) = frame.take() {
                            done_frames.push(f);
                        }
                        false
                    } else {
                        true
                    }
                }
            });
        }
        for f in done_frames {
            self.recycle_mtl4_frame(f);
        }
    }

    /// Blocks until batch `seq` has been handed to the GPU. `false` when a batch in front of it was begun by this
    /// thread and is still open: that wait could never end.
    fn settle(&self, seq: u64) -> bool {
        let me = std::thread::current().id();
        let mut s = self.state.lock().expect("order lock");
        loop {
            if s.next_commit > seq {
                return true;
            }
            if s.open.range(..seq).any(|(_, t)| *t == me) {
                return false;
            }
            s = self.moved.wait(s).expect("order lock");
        }
    }
}

/// Detailed timing and encoder counters captured for the most recently waited Metal command buffer.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct LastBatchTiming {
    /// CPU time from `begin()` to `commit()` (encoding all dispatches + barriers).
    pub encode_seconds: f64,
    /// Wall time from `commit()` to `waitUntilCompleted()` returning.
    pub commit_to_wait_seconds: f64,
    /// Metal GPU span (`GPUEndTime - GPUStartTime`).
    pub gpu_seconds: f64,
    /// Number of compute command encoders opened in the command buffer (always 1 per batch).
    pub compute_encoders: u32,
    pub dispatches: u32,
    pub barriers: u32,
}

/// Empty slot sentinel for the open-addressed `held_seen` buffer-id table.
const HELD_EMPTY: u64 = u64::MAX;

/// Initial power-of-two capacity for `held_seen` (holds up to 256 unique buffers before growing).
const HELD_INIT_SLOTS: usize = 512;

enum BatchEncoder {
    Mtl3 {
        cmd: Option<Retained<ProtocolObject<dyn MTLCommandBuffer>>>,
        enc: Option<Retained<ProtocolObject<dyn MTLComputeCommandEncoder>>>,
    },
    Mtl4 {
        frame: Option<Mtl4Frame>,
        enc: Option<Retained<ProtocolObject<dyn MTL4ComputeCommandEncoder>>>,
    },
}

/// Commands being encoded. Dropping it unrun ends the encoder and discards the command buffer.
pub struct MetalBatch {
    order: Arc<Order>,
    seq: u64,
    committed: bool,
    inner: BatchEncoder,
    /// Raw pointer address of the most recently bound `MTLComputePipelineState` on the encoder.
    last_pipeline: usize,
    /// `(buf_id, byte_start, byte_end)` read since the last barrier.
    read: Vec<(u64, u64, u64)>,
    /// `(buf_id, byte_start, byte_end)` written since the last barrier.
    written: Vec<(u64, u64, u64)>,
    held: Vec<MetalBuffer>,
    /// Open-addressed hash set of `MetalBuffer::id()` already pushed to `held` in this batch.
    held_seen: Vec<u64>,
    leases: Vec<Box<dyn Any + Send>>,
    dispatches: u32,
    barriers: u32,
    began_at: Instant,
}

enum TicketCmd {
    Mtl3(Retained<ProtocolObject<dyn MTLCommandBuffer>>),
    Mtl4 {
        frame: Option<Mtl4Frame>,
        completion: Arc<Mtl4Completion>,
    },
}

/// A committed batch. Dropping it without `wait` blocks until the GPU has run it, so the buffers and scratch leases it
/// holds are never released while in use.
#[must_use = "wait on a ticket; dropping it blocks until the batch has run"]
pub struct MetalTicket {
    order: Arc<Order>,
    seq: u64,
    cmd: TicketCmd,
    held: Vec<MetalBuffer>,
    leases: Vec<Box<dyn Any + Send>>,
    dispatches: u32,
    barriers: u32,
    encode_seconds: f64,
    committed_at: Instant,
    waited: bool,
}

impl Drop for MetalBatch {
    fn drop(&mut self) {
        match &mut self.inner {
            BatchEncoder::Mtl3 { cmd, enc } => {
                if let Some(e) = enc.take() {
                    e.endEncoding();
                }
                if !self.committed {
                    autoreleasepool(|_| {
                        let _ = cmd.take();
                        let MetalQueue::Mtl3(ref q3) = self.order.queue else {
                            unreachable!();
                        };
                        let empty = q3
                            .commandBuffer()
                            .expect("the queue gave no command buffer");
                        empty.encodeWaitForEvent_value(&self.order.event, self.seq);
                        empty.encodeSignalEvent_value(&self.order.event, self.seq + 1);
                        self.order.submit(self.seq, PendingSubmit::Mtl3(empty));
                    });
                }
            }
            BatchEncoder::Mtl4 { frame, enc } => {
                if let Some(e) = enc.take() {
                    e.endEncoding();
                }
                if !self.committed {
                    if let Some(f) = frame.take() {
                        f.cmd.endCommandBuffer();
                        self.order.recycle_mtl4_frame(f);
                    }
                    self.order.submit(self.seq, PendingSubmit::Mtl4SignalOnly);
                }
            }
        }
    }
}

impl Drop for MetalTicket {
    fn drop(&mut self) {
        if self.waited {
            return;
        }
        if self.order.settle(self.seq) {
            match &mut self.cmd {
                TicketCmd::Mtl3(c) => c.waitUntilCompleted(),
                TicketCmd::Mtl4 { frame, completion } => {
                    let _ = completion.wait();
                    if let Some(f) = frame.take() {
                        self.order.recycle_mtl4_frame(f);
                    }
                }
            }
        } else {
            let parked = match &mut self.cmd {
                TicketCmd::Mtl3(c) => ParkedCmd::Mtl3(c.clone()),
                TicketCmd::Mtl4 { frame, completion } => ParkedCmd::Mtl4 {
                    frame: frame.take(),
                    completion: Arc::clone(completion),
                },
            };
            self.order.park(
                parked,
                std::mem::take(&mut self.held),
                std::mem::take(&mut self.leases),
            );
        }
    }
}

impl MetalBatch {
    pub(crate) fn begin(b: &MetalBackend) -> MetalBatch {
        let began_at = Instant::now();
        b.order.sweep();
        let seq = b.order.take();
        let inner = autoreleasepool(|_| match &b.shared.queue {
            MetalQueue::Mtl3(q3) => {
                let cmd = q3
                    .commandBuffer()
                    .expect("the queue gave no command buffer");
                cmd.encodeWaitForEvent_value(&b.order.event, seq);
                let enc = cmd
                    .computeCommandEncoderWithDispatchType(MTLDispatchType::Concurrent)
                    .expect("the command buffer gave no compute encoder");
                BatchEncoder::Mtl3 {
                    cmd: Some(cmd),
                    enc: Some(enc),
                }
            }
            MetalQueue::Mtl4(_) => {
                let frame = b
                    .order
                    .take_mtl4_frame(&b.shared)
                    .expect("Metal 4 command frame");
                frame.cmd.beginCommandBufferWithAllocator(&frame.alloc);
                let enc = frame
                    .cmd
                    .computeCommandEncoder()
                    .expect("Metal 4 command buffer gave no compute encoder");
                // Ensure visibility of untracked buffers written by any prior command buffer on the queue.
                enc.barrierAfterQueueStages_beforeStages_visibilityOptions(
                    MTLStages::Dispatch | MTLStages::Blit,
                    MTLStages::Dispatch | MTLStages::Blit,
                    MTL4VisibilityOptions::Device,
                );
                enc.setArgumentTable(Some(&frame.arg_table));
                BatchEncoder::Mtl4 {
                    frame: Some(frame),
                    enc: Some(enc),
                }
            }
        });
        MetalBatch {
            order: Arc::clone(&b.order),
            seq,
            committed: false,
            inner,
            last_pipeline: 0,
            read: Vec::with_capacity(64),
            written: Vec::with_capacity(32),
            held: Vec::with_capacity(256),
            held_seen: vec![HELD_EMPTY; HELD_INIT_SLOTS],
            leases: Vec::with_capacity(512),
            dispatches: 0,
            barriers: 0,
            began_at,
        }
    }

    #[inline]
    fn hold(&mut self, buf: &MetalBuffer) {
        let id = buf.id();
        if insert_held_id(&mut self.held_seen, self.held.len(), id) {
            self.held.push(buf.clone());
        }
    }

    pub(crate) fn keep(&mut self, lease: Box<dyn Any + Send>) {
        self.leases.push(lease);
    }

    pub(crate) fn dispatch(&mut self, launch: &Launch<'_, MetalBackend>) -> Result<(), GpuError> {
        let p = &launch.pipeline.0;
        if launch.grid.contains(&0) || launch.group.contains(&0) {
            return Err(GpuError::BadLaunch(format!(
                "`{}`: empty grid {:?} or group {:?}",
                p.function, launch.grid, launch.group
            )));
        }
        self.dispatch_common(
            launch.pipeline,
            launch.inputs,
            launch.outputs,
            launch.group,
            DispatchMode::Direct(launch.grid),
        )
    }

    pub(crate) fn dispatch_indirect(
        &mut self,
        launch: &IndirectLaunch<'_, MetalBackend>,
    ) -> Result<(), GpuError> {
        let p = &launch.pipeline.0;
        if launch.group.contains(&0) {
            return Err(GpuError::BadLaunch(format!(
                "`{}`: empty indirect group {:?}",
                p.function, launch.group
            )));
        }
        if !launch.indirect.offset.is_multiple_of(4) {
            return Err(GpuError::BadLaunch(format!(
                "`{}`: indirect buffer offset {} is not 4-byte aligned",
                p.function, launch.indirect.offset
            )));
        }
        if launch.indirect.bytes() < 12 {
            return Err(GpuError::BadLaunch(format!(
                "`{}`: indirect buffer view has {} bytes, need at least 12",
                p.function,
                launch.indirect.bytes()
            )));
        }
        check_view(
            &launch.indirect.buf,
            launch.indirect.offset,
            launch.indirect.bytes(),
            &p.function,
            200,
        )?;
        self.dispatch_common(
            launch.pipeline,
            launch.inputs,
            launch.outputs,
            launch.group,
            DispatchMode::Indirect(launch.indirect),
        )
    }

    fn dispatch_common(
        &mut self,
        pipeline: &super::MetalPipeline,
        inputs: &[Arg<'_, MetalBackend>],
        outputs: &[&View<MetalBackend>],
        group_raw: [u32; 3],
        mode: DispatchMode<'_>,
    ) -> Result<(), GpuError> {
        let p = &pipeline.0;
        if inputs.len() != p.inputs.len() || outputs.len() != p.outputs.len() {
            return Err(GpuError::BadLaunch(format!(
                "`{}` takes {} inputs and {} outputs; the launch gives {} and {}",
                p.function,
                p.inputs.len(),
                p.outputs.len(),
                inputs.len(),
                outputs.len()
            )));
        }
        let threads = u64::from(group_raw[0]) * u64::from(group_raw[1]) * u64::from(group_raw[2]);
        if threads > u64::from(p.max_threads) {
            return Err(GpuError::GroupTooLarge {
                asked: threads as u32,
                limit: p.max_threads,
            });
        }

        // Check every argument before encoding anything.
        let mut read_stack: [Option<(&MetalBuffer, u64, u64)>; 32] = [None; 32];
        let mut n_reads = 0usize;
        let mut read_extra: Vec<(&MetalBuffer, u64, u64)> = Vec::new();
        if let DispatchMode::Indirect(ind) = mode {
            read_stack[n_reads] = Some((&ind.buf, ind.offset, ind.offset + ind.bytes()));
            n_reads += 1;
        }
        for (i, a) in inputs.iter().enumerate() {
            let (elem, scalar) = p.inputs[i];
            match a {
                Arg::Scalar(e, _) => {
                    if !scalar || *e != elem {
                        return Err(GpuError::BadLaunch(format!(
                            "`{}` input {i}: scalar {e:?} where the pipeline has ({elem:?}, scalar {scalar})",
                            p.function
                        )));
                    }
                }
                Arg::Buf(v) | Arg::Shaped(v, _) => {
                    if scalar || v.elem != elem {
                        return Err(GpuError::BadLaunch(format!(
                            "`{}` input {i}: buffer of {:?} where the pipeline has ({elem:?}, scalar {scalar})",
                            p.function, v.elem
                        )));
                    }
                    if matches!(a, Arg::Buf(_)) && p.shape_inputs[i] {
                        return Err(GpuError::BadLaunch(format!(
                            "`{}` input {i} names its shape: pass Arg::Shaped",
                            p.function
                        )));
                    }
                    let bytes = v.bytes();
                    check_view(&v.buf, v.offset, bytes, &p.function, i)?;
                    let entry = (&v.buf, v.offset, v.offset + bytes);
                    if n_reads < read_stack.len() {
                        read_stack[n_reads] = Some(entry);
                        n_reads += 1;
                    } else {
                        read_extra.push(entry);
                    }
                }
            }
        }
        for (i, v) in outputs.iter().enumerate() {
            if v.elem != p.outputs[i] {
                return Err(GpuError::BadLaunch(format!(
                    "`{}` output {i}: {:?} where the pipeline has {:?}",
                    p.function, v.elem, p.outputs[i]
                )));
            }
            check_view(&v.buf, v.offset, v.bytes(), &p.function, 100 + i)?;
        }

        let mut conflict = read_stack[..n_reads]
            .iter()
            .flatten()
            .chain(read_extra.iter())
            .any(|&(b, s, e)| range_overlaps(b.id(), s, e, &self.written));
        if !conflict {
            conflict = outputs.iter().any(|v| {
                let id = v.buf.id();
                let s = v.offset;
                let e = s + v.bytes();
                range_overlaps(id, s, e, &self.written) || range_overlaps(id, s, e, &self.read)
            });
        }

        let pipe_ptr = (&*p.raw as *const ProtocolObject<_>) as usize;
        match &mut self.inner {
            BatchEncoder::Mtl3 { enc, .. } => {
                let enc = enc.as_ref().expect("batch already ended");
                if conflict {
                    enc.memoryBarrierWithScope(MTLBarrierScope::Buffers);
                    self.barriers += 1;
                    self.read.clear();
                    self.written.clear();
                }
                if self.last_pipeline != pipe_ptr {
                    enc.setComputePipelineState(&p.raw);
                    self.last_pipeline = pipe_ptr;
                }
                encode_args_mtl3(enc, inputs, outputs, &p.shape_inputs);
                match mode {
                    DispatchMode::Direct(grid) => {
                        let group = [
                            group_raw[0].min(grid[0]),
                            group_raw[1].min(grid[1]),
                            group_raw[2].min(grid[2]),
                        ];
                        let mtl_group = MTLSize {
                            width: group[0] as usize,
                            height: group[1] as usize,
                            depth: group[2] as usize,
                        };
                        if grid[0].is_multiple_of(group[0])
                            && grid[1].is_multiple_of(group[1])
                            && grid[2].is_multiple_of(group[2])
                        {
                            let tg_grid = MTLSize {
                                width: (grid[0] / group[0]) as usize,
                                height: (grid[1] / group[1]) as usize,
                                depth: (grid[2] / group[2]) as usize,
                            };
                            enc.dispatchThreadgroups_threadsPerThreadgroup(tg_grid, mtl_group);
                        } else {
                            let mtl_grid = MTLSize {
                                width: grid[0] as usize,
                                height: grid[1] as usize,
                                depth: grid[2] as usize,
                            };
                            enc.dispatchThreads_threadsPerThreadgroup(mtl_grid, mtl_group);
                        }
                    }
                    DispatchMode::Indirect(ind) => {
                        let mtl_group = MTLSize {
                            width: group_raw[0] as usize,
                            height: group_raw[1] as usize,
                            depth: group_raw[2] as usize,
                        };
                        // SAFETY: `ind` was validated 4-byte aligned with `>= 12` bytes inside `ind.buf`,
                        // and `ind.buf` is held alive for the batch.
                        unsafe {
                            enc.dispatchThreadgroupsWithIndirectBuffer_indirectBufferOffset_threadsPerThreadgroup(
                                &ind.buf.0.raw,
                                ind.offset as usize,
                                mtl_group,
                            );
                        }
                    }
                }
            }
            BatchEncoder::Mtl4 { frame, enc } => {
                let enc = enc.as_ref().expect("batch already ended");
                let frame = frame.as_mut().expect("batch already ended");
                if conflict {
                    enc.barrierAfterEncoderStages_beforeEncoderStages_visibilityOptions(
                        MTLStages::Dispatch,
                        MTLStages::Dispatch,
                        MTL4VisibilityOptions::Device,
                    );
                    self.barriers += 1;
                    self.read.clear();
                    self.written.clear();
                }
                if self.last_pipeline != pipe_ptr {
                    enc.setComputePipelineState(&p.raw);
                    self.last_pipeline = pipe_ptr;
                }
                encode_args_mtl4(frame, inputs, outputs, &p.shape_inputs)?;
                match mode {
                    DispatchMode::Direct(grid) => {
                        let group = [
                            group_raw[0].min(grid[0]),
                            group_raw[1].min(grid[1]),
                            group_raw[2].min(grid[2]),
                        ];
                        let mtl_group = MTLSize {
                            width: group[0] as usize,
                            height: group[1] as usize,
                            depth: group[2] as usize,
                        };
                        if grid[0].is_multiple_of(group[0])
                            && grid[1].is_multiple_of(group[1])
                            && grid[2].is_multiple_of(group[2])
                        {
                            let tg_grid = MTLSize {
                                width: (grid[0] / group[0]) as usize,
                                height: (grid[1] / group[1]) as usize,
                                depth: (grid[2] / group[2]) as usize,
                            };
                            enc.dispatchThreadgroups_threadsPerThreadgroup(tg_grid, mtl_group);
                        } else {
                            let mtl_grid = MTLSize {
                                width: grid[0] as usize,
                                height: grid[1] as usize,
                                depth: grid[2] as usize,
                            };
                            enc.dispatchThreads_threadsPerThreadgroup(mtl_grid, mtl_group);
                        }
                    }
                    DispatchMode::Indirect(ind) => {
                        let mtl_group = MTLSize {
                            width: group_raw[0] as usize,
                            height: group_raw[1] as usize,
                            depth: group_raw[2] as usize,
                        };
                        let addr = ind.buf.gpu_address() + ind.offset;
                        // SAFETY: `addr` is 4-byte aligned, points to `>= 12` bytes of a resident `MTLBuffer` held alive
                        // until GPU completion.
                        unsafe {
                            enc.dispatchThreadgroupsWithIndirectBuffer_threadsPerThreadgroup(
                                addr, mtl_group,
                            );
                        }
                    }
                }
            }
        }

        self.dispatches += 1;
        for &(b, s, e) in read_stack[..n_reads]
            .iter()
            .flatten()
            .chain(read_extra.iter())
        {
            self.read.push((b.id(), s, e));
            self.hold(b);
        }
        for v in outputs {
            let s = v.offset;
            self.written.push((v.buf.id(), s, s + v.bytes()));
            self.hold(&v.buf);
        }
        Ok(())
    }

    pub(crate) fn commit(mut self, b: &MetalBackend) -> MetalTicket {
        b.shared.residency.lock().expect("residency lock").commit();
        self.committed = true;
        let encode_seconds = self.began_at.elapsed().as_secs_f64();
        let committed_at = Instant::now();
        let ticket_cmd = match &mut self.inner {
            BatchEncoder::Mtl3 { cmd, enc } => {
                if let Some(e) = enc.take() {
                    e.endEncoding();
                }
                let c = cmd.take().expect("batch already committed");
                c.encodeSignalEvent_value(&self.order.event, self.seq + 1);
                self.order.submit(self.seq, PendingSubmit::Mtl3(c.clone()));
                TicketCmd::Mtl3(c)
            }
            BatchEncoder::Mtl4 { frame, enc } => {
                if let Some(e) = enc.take() {
                    e.endEncoding();
                }
                let f = frame.take().expect("batch already committed");
                f.cmd.endCommandBuffer();
                let completion = Mtl4Completion::new();
                let cmd_clone = f.cmd.clone();
                self.order.submit(
                    self.seq,
                    PendingSubmit::Mtl4 {
                        cmd: cmd_clone,
                        completion: Arc::clone(&completion),
                    },
                );
                TicketCmd::Mtl4 {
                    frame: Some(f),
                    completion,
                }
            }
        };
        MetalTicket {
            order: Arc::clone(&self.order),
            seq: self.seq,
            cmd: ticket_cmd,
            held: std::mem::take(&mut self.held),
            leases: std::mem::take(&mut self.leases),
            dispatches: self.dispatches,
            barriers: self.barriers,
            encode_seconds,
            committed_at,
            waited: false,
        }
    }
}

enum DispatchMode<'a> {
    Direct([u32; 3]),
    Indirect(&'a View<MetalBackend>),
}

fn encode_args_mtl3(
    enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
    inputs: &[Arg<'_, MetalBackend>],
    outputs: &[&View<MetalBackend>],
    shape_inputs: &[bool],
) {
    let mut index = 0usize;
    let mut buf_ptrs: [*const ProtocolObject<dyn MTLBuffer>; 32] = [std::ptr::null(); 32];
    let mut buf_offs: [usize; 32] = [0; 32];
    let mut run_start = 0usize;
    let mut run_len = 0usize;
    let flush_bufs = |run_start: usize,
                      run_len: &mut usize,
                      buf_ptrs: &[*const ProtocolObject<dyn MTLBuffer>; 32],
                      buf_offs: &[usize; 32]| {
        let n = *run_len;
        if n == 0 {
            return;
        }
        if n == 1 {
            // SAFETY: `buf_ptrs[0]` points to a live `MTLBuffer` held by this batch, and `buf_offs[0]` is within bounds.
            unsafe {
                let b: &ProtocolObject<dyn MTLBuffer> = &*buf_ptrs[0];
                enc.setBuffer_offset_atIndex(Some(b), buf_offs[0], run_start);
            }
        } else {
            // SAFETY: `buf_ptrs[..n]` and `buf_offs[..n]` hold valid buffers and checked offsets for slots `run_start..run_start+n`.
            unsafe {
                enc.setBuffers_offsets_withRange(
                    NonNull::new_unchecked(buf_ptrs.as_ptr().cast_mut()),
                    NonNull::new_unchecked(buf_offs.as_ptr().cast_mut()),
                    NSRange {
                        location: run_start,
                        length: n,
                    },
                );
            }
        }
        *run_len = 0;
    };
    let push_buf = |index: &mut usize,
                    b: &MetalBuffer,
                    off: usize,
                    run_start: &mut usize,
                    run_len: &mut usize,
                    buf_ptrs: &mut [*const ProtocolObject<dyn MTLBuffer>; 32],
                    buf_offs: &mut [usize; 32]| {
        if *run_len == buf_ptrs.len() {
            flush_bufs(*run_start, run_len, buf_ptrs, buf_offs);
        }
        if *run_len == 0 {
            *run_start = *index;
        }
        buf_ptrs[*run_len] = &*b.0.raw as *const ProtocolObject<_>;
        buf_offs[*run_len] = off;
        *run_len += 1;
        *index += 1;
    };
    for (i, a) in inputs.iter().enumerate() {
        match a {
            Arg::Scalar(e, bytes) => {
                flush_bufs(run_start, &mut run_len, &buf_ptrs, &buf_offs);
                // SAFETY: `bytes` lives across the call and holds at least `e.size()` bytes; Metal copies them.
                unsafe {
                    enc.setBytes_length_atIndex(
                        NonNull::from(bytes).cast::<c_void>(),
                        e.size(),
                        index,
                    );
                }
                index += 1;
            }
            Arg::Buf(v) | Arg::Shaped(v, _) => {
                push_buf(
                    &mut index,
                    &v.buf,
                    v.offset as usize,
                    &mut run_start,
                    &mut run_len,
                    &mut buf_ptrs,
                    &mut buf_offs,
                );
                if shape_inputs[i] {
                    flush_bufs(run_start, &mut run_len, &buf_ptrs, &buf_offs);
                    let shape: &[i32] = match a {
                        Arg::Shaped(_, s) => s,
                        _ => unreachable!("checked above"),
                    };
                    let shape = if shape.is_empty() { &[0i32][..] } else { shape };
                    // SAFETY: `shape` lives across the call; Metal copies `4 · len` bytes.
                    unsafe {
                        enc.setBytes_length_atIndex(
                            NonNull::from(shape).cast::<c_void>(),
                            std::mem::size_of_val(shape),
                            index,
                        );
                    }
                    index += 1;
                }
            }
        }
    }
    for v in outputs {
        push_buf(
            &mut index,
            &v.buf,
            v.offset as usize,
            &mut run_start,
            &mut run_len,
            &mut buf_ptrs,
            &mut buf_offs,
        );
    }
    flush_bufs(run_start, &mut run_len, &buf_ptrs, &buf_offs);
}

fn encode_args_mtl4(
    frame: &mut Mtl4Frame,
    inputs: &[Arg<'_, MetalBackend>],
    outputs: &[&View<MetalBackend>],
    shape_inputs: &[bool],
) -> Result<(), GpuError> {
    let mut index = 0usize;
    for (i, a) in inputs.iter().enumerate() {
        match a {
            Arg::Scalar(e, bytes) => {
                let addr = frame.push_const(&bytes[..e.size()])?;
                // SAFETY: `index < 31` (`maxBufferBindCount = 31`) and `addr` points inside a resident constant buffer.
                unsafe {
                    frame.arg_table.setAddress_atIndex(addr, index);
                }
                index += 1;
            }
            Arg::Buf(v) | Arg::Shaped(v, _) => {
                let addr = v.buf.gpu_address() + v.offset;
                // SAFETY: `index < 31` and `addr` points inside a checked, resident user buffer held by this batch.
                unsafe {
                    frame.arg_table.setAddress_atIndex(addr, index);
                }
                index += 1;
                if shape_inputs[i] {
                    let shape: &[i32] = match a {
                        Arg::Shaped(_, s) => s,
                        _ => unreachable!("checked above"),
                    };
                    let shape = if shape.is_empty() { &[0i32][..] } else { shape };
                    let raw_bytes: &[u8] =
                        // SAFETY: `[i32]` has no padding and is valid to view as little-endian bytes for reading.
                        unsafe {
                            std::slice::from_raw_parts(
                                shape.as_ptr().cast::<u8>(),
                                std::mem::size_of_val(shape),
                            )
                        };
                    let s_addr = frame.push_const(raw_bytes)?;
                    // SAFETY: `index < 31` and `s_addr` points inside a resident constant buffer.
                    unsafe {
                        frame.arg_table.setAddress_atIndex(s_addr, index);
                    }
                    index += 1;
                }
            }
        }
    }
    for v in outputs {
        let addr = v.buf.gpu_address() + v.offset;
        // SAFETY: `index < 31` and `addr` points inside a checked, resident user buffer held by this batch.
        unsafe {
            frame.arg_table.setAddress_atIndex(addr, index);
        }
        index += 1;
    }
    Ok(())
}

#[inline]
fn held_hash(id: u64) -> usize {
    // SplitMix64 finalizer bit-mix for sequential atomic buffer ids.
    let mut x = id.wrapping_mul(0x9e37_79b9_7f4a_7c15);
    x ^= x >> 30;
    x = x.wrapping_mul(0xbf58_476d_1ce4_e5b9);
    (x ^ (x >> 27)) as usize
}

fn insert_held_id(table: &mut Vec<u64>, current_held: usize, id: u64) -> bool {
    if id == HELD_EMPTY {
        return true;
    }
    if (current_held + 1) * 2 >= table.len() {
        let new_len = (table.len() * 2).max(HELD_INIT_SLOTS);
        let mut next = vec![HELD_EMPTY; new_len];
        let mask = new_len - 1;
        for &existing in table.iter() {
            if existing == HELD_EMPTY {
                continue;
            }
            let mut idx = held_hash(existing) & mask;
            while next[idx] != HELD_EMPTY {
                idx = (idx + 1) & mask;
            }
            next[idx] = existing;
        }
        *table = next;
    }
    let mask = table.len() - 1;
    let mut idx = held_hash(id) & mask;
    loop {
        let slot = table[idx];
        if slot == id {
            return false;
        }
        if slot == HELD_EMPTY {
            table[idx] = id;
            return true;
        }
        idx = (idx + 1) & mask;
    }
}

#[inline]
fn range_overlaps(id: u64, start: u64, end: u64, list: &[(u64, u64, u64)]) -> bool {
    list.iter()
        .any(|&(oid, ostart, oend)| oid == id && start < oend && ostart < end)
}

fn check_view(
    buf: &MetalBuffer,
    offset: u64,
    bytes: u64,
    function: &str,
    arg: usize,
) -> Result<(), GpuError> {
    if offset.checked_add(bytes).is_none_or(|end| end > buf.len()) {
        return Err(GpuError::BadLaunch(format!(
            "`{function}` argument {arg}: {bytes} bytes at offset {offset} of a {}-byte buffer",
            buf.len()
        )));
    }
    Ok(())
}

impl MetalTicket {
    pub(crate) fn wait(mut self) -> Result<(BatchStats, LastBatchTiming), GpuError> {
        self.order.sweep();
        if !self.order.settle(self.seq) {
            let parked = match &mut self.cmd {
                TicketCmd::Mtl3(c) => ParkedCmd::Mtl3(c.clone()),
                TicketCmd::Mtl4 { frame, completion } => ParkedCmd::Mtl4 {
                    frame: frame.take(),
                    completion: Arc::clone(completion),
                },
            };
            self.order.park(
                parked,
                std::mem::take(&mut self.held),
                std::mem::take(&mut self.leases),
            );
            self.waited = true;
            return Err(GpuError::BadLaunch(
                "the batch is held back behind a batch this thread began and has neither committed nor dropped: waiting would never end".into(),
            ));
        }
        let (gpu_seconds, gpu_err) = match &mut self.cmd {
            TicketCmd::Mtl3(c) => {
                c.waitUntilCompleted();
                let status = c.status();
                let gs = c.GPUEndTime() - c.GPUStartTime();
                let err = if status != MTLCommandBufferStatus::Completed {
                    Some(
                        c.error()
                            .map(|e| e.localizedDescription().to_string())
                            .unwrap_or_else(|| format!("status {}", status.0)),
                    )
                } else {
                    None
                };
                (gs, err)
            }
            TicketCmd::Mtl4 { frame, completion } => {
                let fb = completion.wait();
                if let Some(f) = frame.take() {
                    self.order.recycle_mtl4_frame(f);
                }
                (fb.gpu_seconds, fb.error)
            }
        };
        let commit_to_wait_seconds = self.committed_at.elapsed().as_secs_f64();
        self.waited = true;
        let stats = BatchStats {
            gpu_seconds,
            dispatches: self.dispatches,
            barriers: self.barriers,
        };
        let timing = LastBatchTiming {
            encode_seconds: self.encode_seconds,
            commit_to_wait_seconds,
            gpu_seconds,
            compute_encoders: 1,
            dispatches: self.dispatches,
            barriers: self.barriers,
        };
        self.held.clear();
        self.leases.clear();
        if let Some(log) = gpu_err {
            return Err(GpuError::Command { log });
        }
        Ok((stats, timing))
    }
}

pub(crate) fn touch(b: &MetalBackend) {
    use objc2_metal::MTLBlitCommandEncoder;
    autoreleasepool(|_| {
        b.shared.residency.lock().expect("residency lock").refresh();
        let scratch = b.touch_scratch();
        match &b.shared.queue {
            MetalQueue::Mtl3(q3) => {
                let Some(cmd) = q3.commandBuffer() else {
                    return;
                };
                let Some(blit) = cmd.blitCommandEncoder() else {
                    return;
                };
                blit.fillBuffer_range_value(&scratch.0.raw, NSRange::new(0, 4), 0);
                blit.endEncoding();
                cmd.commit();
                cmd.waitUntilCompleted();
            }
            MetalQueue::Mtl4(q4) => {
                let Ok(frame) = b.order.take_mtl4_frame(&b.shared) else {
                    return;
                };
                frame.cmd.beginCommandBufferWithAllocator(&frame.alloc);
                if let Some(enc) = frame.cmd.computeCommandEncoder() {
                    // SAFETY: `scratch` is a 4-byte resident buffer; range `0..4` is in bounds.
                    unsafe {
                        enc.fillBuffer_range_value(&scratch.0.raw, NSRange::new(0, 4), 0);
                    }
                    enc.endEncoding();
                }
                frame.cmd.endCommandBuffer();
                let completion = Mtl4Completion::new();
                let opts = MTL4CommitOptions::new();
                let comp = Arc::clone(&completion);
                let block = RcBlock::new(
                    move |fb_ptr: NonNull<ProtocolObject<dyn MTL4CommitFeedback>>| {
                        // SAFETY: valid feedback reference from Metal.
                        let fb = unsafe { fb_ptr.as_ref() };
                        let error = fb.error().map(|e| e.localizedDescription().to_string());
                        let gpu_seconds = (fb.GPUEndTime() - fb.GPUStartTime()).max(0.0);
                        comp.complete(Mtl4Feedback { gpu_seconds, error });
                    },
                );
                // SAFETY: valid Objective-C block pointer.
                unsafe {
                    opts.addFeedbackHandler(RcBlock::as_ptr(&block));
                }
                let mut cmd_ptr = NonNull::from(&*frame.cmd);
                // SAFETY: `cmd_ptr` points to 1 live `MTL4CommandBuffer`.
                unsafe {
                    q4.commit_count_options(NonNull::from(&mut cmd_ptr), 1, &opts);
                }
                let _ = completion.wait();
                b.order.recycle_mtl4_frame(frame);
            }
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::{Backend, BufKind, Instance, KernelDef, Lang, View};
    use crate::elem::Elem;
    use crate::metal::metal;

    #[test]
    fn held_dedup_and_range_barriers() {
        let b = metal().expect("metal backend");
        let pipe = b
            .pipeline(
                &KernelDef {
                    name: "held_dedup_fill",
                    lang: Lang::Msl,
                    header: String::new(),
                    body: "const uint i = thread_position_in_grid.x; if (i < n) out[i] = in_v[i];"
                        .to_string(),
                    inputs: vec!["in_v", "n"],
                    outputs: vec!["out"],
                },
                &Instance {
                    templates: &[],
                    inputs: &[(Elem::F32, false), (Elem::U32, true)],
                    outputs: &[Elem::F32],
                },
            )
            .expect("compile");

        let src = b.alloc(1024, BufKind::Weights).expect("src");
        let dst = b.alloc(1024, BufKind::Scratch).expect("dst");
        let v_src0 = View::new(src.clone(), Elem::F32, 64);
        let v_src1 = View::new(src.clone(), Elem::F32, 64).slice(0, 64);
        let v_dst0 = View::new(dst.clone(), Elem::F32, 64);

        let mut batch = b.begin();
        for _ in 0..8 {
            b.dispatch(
                &mut batch,
                &Launch {
                    pipeline: &pipe,
                    inputs: &[Arg::Buf(&v_src0), Arg::scalar_u32(64)],
                    outputs: &[&v_dst0],
                    grid: [64, 1, 1],
                    group: [64, 1, 1],
                },
            )
            .expect("dispatch");
        }
        assert_eq!(
            batch.held.len(),
            2,
            "duplicate src/dst must be deduplicated"
        );
        assert_eq!(
            batch.barriers, 7,
            "overlapping output writes must insert barriers"
        );

        let mut b2 = b.begin();
        let out_a = View::new(dst.clone(), Elem::F32, 128).slice(0, 64);
        let out_b = View::new(dst.clone(), Elem::F32, 128).slice(64, 64);
        b.dispatch(
            &mut b2,
            &Launch {
                pipeline: &pipe,
                inputs: &[Arg::Buf(&v_src1), Arg::scalar_u32(64)],
                outputs: &[&out_a],
                grid: [64, 1, 1],
                group: [64, 1, 1],
            },
        )
        .expect("a");
        b.dispatch(
            &mut b2,
            &Launch {
                pipeline: &pipe,
                inputs: &[Arg::Buf(&v_src1), Arg::scalar_u32(64)],
                outputs: &[&out_b],
                grid: [64, 1, 1],
                group: [64, 1, 1],
            },
        )
        .expect("b");
        assert_eq!(b2.held.len(), 2);
        assert_eq!(
            b2.barriers, 0,
            "disjoint output slices must not insert barriers"
        );
        let t1 = b.commit(batch);
        let t2 = b.commit(b2);
        b.wait(t1).expect("wait t1");
        b.wait(t2).expect("wait t2");
    }
}
