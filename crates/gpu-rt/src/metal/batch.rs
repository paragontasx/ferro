//! Batches: one command buffer with one concurrent compute encoder (R4); a buffer barrier goes before a dispatch that
//! reads a byte range overlapping one written since the last barrier, or writes a byte range overlapping one read or
//! written since then. Dispatches therefore behave as if run in the order encoded while disjoint slices of one buffer
//! run concurrently.
//!
//! Between batches: buffers are untracked (R2), so the queue alone does not order two command buffers in flight. Every
//! batch takes a sequence number when it begins; its command buffer waits on the backend's `MTLEvent` for the value
//! of the batch begun before it and signals its own when done (here
//! every batch runs after the one begun before it, which is simpler and never stale). Command buffers reach the GPU in
//! begin order: a batch committed before an earlier-begun one is held back until that one is committed or dropped
//! (otherwise it would sit in the queue ahead of the command buffer it waits for). A batch dropped unrun still signals,
//! through an empty command buffer, so later batches never wait forever. `wait` on a ticket still held back blocks
//! until another thread commits or drops the batch in front of it; when that batch was begun by the waiting thread
//! itself the wait could never end, and `wait` refuses instead.

use std::any::Any;
use std::collections::BTreeMap;
use std::ffi::c_void;
use std::ptr::NonNull;
use std::sync::{Arc, Mutex};
use std::time::Instant;

use objc2::rc::{Retained, autoreleasepool};
use objc2::runtime::ProtocolObject;
use objc2_foundation::NSRange;
use objc2_metal::{
    MTLBarrierScope, MTLCommandBuffer, MTLCommandBufferStatus, MTLCommandEncoder, MTLCommandQueue,
    MTLComputeCommandEncoder, MTLDevice, MTLDispatchType, MTLEvent, MTLSize,
};

use crate::backend::{Arg, BatchStats, Launch};
use crate::error::GpuError;

use super::MetalBackend;
use super::buffer::MetalBuffer;
use super::device::{Device, Queue};

/// The order of batches on the queue: an event, and which sequence numbers are committed or dropped.
pub(crate) struct Order {
    event: Retained<ProtocolObject<dyn MTLEvent>>,
    queue: Retained<Queue>,
    state: Mutex<OrderState>,
    /// Signalled whenever command buffers are handed to the GPU.
    moved: std::sync::Condvar,
    /// Tickets released before they could be waited on (an earlier batch was still unsettled): their buffers and
    /// leases stay here until their command buffer has run.
    parked: Mutex<Vec<Parked>>,
}

struct Parked {
    cmd: Retained<ProtocolObject<dyn MTLCommandBuffer>>,
    _held: Vec<MetalBuffer>,
    _leases: Vec<Box<dyn Any + Send>>,
}

struct OrderState {
    /// The next batch's sequence number.
    next: u64,
    /// The sequence number of the next command buffer to hand to the GPU.
    next_commit: u64,
    /// Command buffers committed (or replaced on drop) ahead of their turn.
    pending: BTreeMap<u64, Retained<ProtocolObject<dyn MTLCommandBuffer>>>,
    /// Batches begun and not yet committed or dropped, with the thread that began them.
    open: BTreeMap<u64, std::thread::ThreadId>,
}

// SAFETY: the event is only used to encode waits and signals into command buffers, which Metal allows from any
// thread; the bookkeeping is under the mutex.
unsafe impl Send for Order {}
// SAFETY: as above.
unsafe impl Sync for Order {}

/// Cap on uncommitted (`open + pending`) batches allowed from non-oldest threads so concurrent
/// callers sharing one `MetalBackend` can never exhaust `MTLCommandQueue`'s command-buffer pool
/// and deadlock the owner of the oldest open batch.
const MAX_UNCOMMITTED: usize = 32;

impl Order {
    pub(crate) fn new(device: &Device, queue: Retained<Queue>) -> Result<Arc<Order>, GpuError> {
        let event = device
            .newEvent()
            .ok_or_else(|| GpuError::Unavailable("the device gave no event".into()))?;
        Ok(Arc::new(Order {
            event,
            queue,
            state: Mutex::new(OrderState {
                next: 0,
                next_commit: 0,
                pending: BTreeMap::new(),
                open: BTreeMap::new(),
            }),
            moved: std::sync::Condvar::new(),
            parked: Mutex::new(Vec::new()),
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

    /// Hands `cmd` (batch `seq`) to the GPU in begin order: now if every earlier batch is out, else when they are.
    fn submit(&self, seq: u64, cmd: Retained<ProtocolObject<dyn MTLCommandBuffer>>) {
        let mut s = self.state.lock().expect("order lock");
        s.open.remove(&seq);
        s.pending.insert(seq, cmd);
        loop {
            let at = s.next_commit;
            let Some(c) = s.pending.remove(&at) else {
                break;
            };
            c.commit();
            s.next_commit += 1;
        }
        drop(s);
        self.moved.notify_all();
    }

    /// Keeps a ticket's resources until its command buffer has run.
    fn park(
        &self,
        cmd: Retained<ProtocolObject<dyn MTLCommandBuffer>>,
        held: Vec<MetalBuffer>,
        leases: Vec<Box<dyn Any + Send>>,
    ) {
        self.parked.lock().expect("park lock").push(Parked {
            cmd,
            _held: held,
            _leases: leases,
        });
    }

    /// Releases parked resources whose command buffer has completed (or failed).
    fn sweep(&self) {
        self.parked
            .lock()
            .expect("park lock")
            .retain(|p| p.cmd.status().0 < MTLCommandBufferStatus::Completed.0);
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

/// Commands being encoded. Dropping it unrun ends the encoder and discards the command buffer.
pub struct MetalBatch {
    order: Arc<Order>,
    seq: u64,
    committed: bool,
    cmd: Option<Retained<ProtocolObject<dyn MTLCommandBuffer>>>,
    enc: Option<Retained<ProtocolObject<dyn MTLComputeCommandEncoder>>>,
    /// Raw pointer address of the most recently bound `MTLComputePipelineState` on `enc`.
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

/// A committed batch. Dropping it without `wait` blocks until the GPU has run it, so the buffers and scratch leases it
/// holds are never released while in use.
#[must_use = "wait on a ticket; dropping it blocks until the batch has run"]
pub struct MetalTicket {
    order: Arc<Order>,
    seq: u64,
    cmd: Retained<ProtocolObject<dyn MTLCommandBuffer>>,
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
        if let Some(enc) = self.enc.take() {
            enc.endEncoding();
        }
        if !self.committed {
            // Release the discarded command buffer's queue slot BEFORE allocating the empty
            // sequence-advancing replacement, so dropping never needs a second queue slot.
            autoreleasepool(|_| {
                let _ = self.cmd.take();
                let cmd = self
                    .order
                    .queue
                    .commandBuffer()
                    .expect("the queue gave no command buffer");
                cmd.encodeWaitForEvent_value(&self.order.event, self.seq);
                cmd.encodeSignalEvent_value(&self.order.event, self.seq + 1);
                self.order.submit(self.seq, cmd);
            });
        }
    }
}

impl Drop for MetalTicket {
    fn drop(&mut self) {
        if self.waited {
            return;
        }
        if self.order.settle(self.seq) {
            self.cmd.waitUntilCompleted();
        } else {
            // An earlier batch is unsettled: waiting could never end. Keep the resources until the GPU has run it.
            self.order.park(
                self.cmd.clone(),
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
        autoreleasepool(|_| {
            let cmd = b
                .shared
                .queue
                .commandBuffer()
                .expect("the queue gave no command buffer");
            cmd.encodeWaitForEvent_value(&b.order.event, seq);
            let enc = cmd
                .computeCommandEncoderWithDispatchType(MTLDispatchType::Concurrent)
                .expect("the command buffer gave no compute encoder");
            MetalBatch {
                order: Arc::clone(&b.order),
                seq,
                committed: false,
                cmd: Some(cmd),
                enc: Some(enc),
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
        })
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
        if launch.inputs.len() != p.inputs.len() || launch.outputs.len() != p.outputs.len() {
            return Err(GpuError::BadLaunch(format!(
                "`{}` takes {} inputs and {} outputs; the launch gives {} and {}",
                p.function,
                p.inputs.len(),
                p.outputs.len(),
                launch.inputs.len(),
                launch.outputs.len()
            )));
        }
        let threads =
            u64::from(launch.group[0]) * u64::from(launch.group[1]) * u64::from(launch.group[2]);
        if threads > u64::from(p.max_threads) {
            return Err(GpuError::GroupTooLarge {
                asked: threads as u32,
                limit: p.max_threads,
            });
        }
        if launch.grid.contains(&0) || launch.group.contains(&0) {
            return Err(GpuError::BadLaunch(format!(
                "`{}`: empty grid {:?} or group {:?}",
                p.function, launch.grid, launch.group
            )));
        }
        // Check every argument before encoding anything.
        let mut read_stack: [Option<(&MetalBuffer, u64, u64)>; 32] = [None; 32];
        let mut n_reads = 0usize;
        let mut read_extra: Vec<(&MetalBuffer, u64, u64)> = Vec::new();
        for (i, a) in launch.inputs.iter().enumerate() {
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
        for (i, v) in launch.outputs.iter().enumerate() {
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
            conflict = launch.outputs.iter().any(|v| {
                let id = v.buf.id();
                let s = v.offset;
                let e = s + v.bytes();
                range_overlaps(id, s, e, &self.written) || range_overlaps(id, s, e, &self.read)
            });
        }
        let enc = self.enc.as_ref().expect("batch already ended");
        if conflict {
            enc.memoryBarrierWithScope(MTLBarrierScope::Buffers);
            self.barriers += 1;
            self.read.clear();
            self.written.clear();
        }
        let pipe_ptr = (&*p.raw as *const ProtocolObject<_>) as usize;
        if self.last_pipeline != pipe_ptr {
            enc.setComputePipelineState(&p.raw);
            self.last_pipeline = pipe_ptr;
        }
        let mut index = 0usize;
        let mut buf_ptrs: [*const ProtocolObject<dyn objc2_metal::MTLBuffer>; 32] =
            [std::ptr::null(); 32];
        let mut buf_offs: [usize; 32] = [0; 32];
        let mut run_start = 0usize;
        let mut run_len = 0usize;
        let flush_bufs = |run_start: usize,
                          run_len: &mut usize,
                          buf_ptrs: &[*const ProtocolObject<dyn objc2_metal::MTLBuffer>; 32],
                          buf_offs: &[usize; 32]| {
            let n = *run_len;
            if n == 0 {
                return;
            }
            if n == 1 {
                // SAFETY: `buf_ptrs[0]` points to a live `MTLBuffer` held by this batch, and `buf_offs[0]` is within bounds.
                unsafe {
                    let b: &ProtocolObject<dyn objc2_metal::MTLBuffer> = &*buf_ptrs[0];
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
                        buf_ptrs: &mut [*const ProtocolObject<dyn objc2_metal::MTLBuffer>; 32],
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
        for (i, a) in launch.inputs.iter().enumerate() {
            match a {
                Arg::Scalar(e, bytes) => {
                    flush_bufs(run_start, &mut run_len, &buf_ptrs, &buf_offs);
                    // SAFETY: `bytes` lives across the call and holds at least `e.size()` bytes; Metal copies them
                    // into the command buffer.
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
                    if p.shape_inputs[i] {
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
        for v in launch.outputs {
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
        let grid = MTLSize {
            width: launch.grid[0] as usize,
            height: launch.grid[1] as usize,
            depth: launch.grid[2] as usize,
        };
        let group = MTLSize {
            width: launch.group[0].min(launch.grid[0]) as usize,
            height: launch.group[1].min(launch.grid[1]) as usize,
            depth: launch.group[2].min(launch.grid[2]) as usize,
        };
        enc.dispatchThreads_threadsPerThreadgroup(grid, group);
        self.dispatches += 1;
        for &(b, s, e) in read_stack[..n_reads]
            .iter()
            .flatten()
            .chain(read_extra.iter())
        {
            self.read.push((b.id(), s, e));
            self.hold(b);
        }
        for v in launch.outputs {
            let s = v.offset;
            self.written.push((v.buf.id(), s, s + v.bytes()));
            self.hold(&v.buf);
        }
        Ok(())
    }

    pub(crate) fn commit(mut self, b: &MetalBackend) -> MetalTicket {
        if let Some(enc) = self.enc.take() {
            enc.endEncoding();
        }
        let cmd = self.cmd.take().expect("batch already committed");
        cmd.encodeSignalEvent_value(&self.order.event, self.seq + 1);
        b.shared.residency.lock().expect("residency lock").commit();
        self.committed = true;
        let encode_seconds = self.began_at.elapsed().as_secs_f64();
        let committed_at = Instant::now();
        self.order.submit(self.seq, cmd.clone());
        MetalTicket {
            order: Arc::clone(&self.order),
            seq: self.seq,
            cmd,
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
        // Fallback: never collide with empty sentinel.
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
            self.order.park(
                self.cmd.clone(),
                std::mem::take(&mut self.held),
                std::mem::take(&mut self.leases),
            );
            self.waited = true;
            return Err(GpuError::BadLaunch(
                "the batch is held back behind a batch this thread began and has neither committed nor dropped: waiting would never end".into(),
            ));
        }
        self.cmd.waitUntilCompleted();
        let commit_to_wait_seconds = self.committed_at.elapsed().as_secs_f64();
        self.waited = true;
        let status = self.cmd.status();
        let gpu_seconds = self.cmd.GPUEndTime() - self.cmd.GPUStartTime();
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
        if status != MTLCommandBufferStatus::Completed {
            let log = self
                .cmd
                .error()
                .map(|e| e.localizedDescription().to_string())
                .unwrap_or_else(|| format!("status {}", status.0));
            return Err(GpuError::Command { log });
        }
        Ok((stats, timing))
    }
}

pub(crate) fn touch(b: &MetalBackend) {
    use objc2_foundation::NSRange;
    use objc2_metal::MTLBlitCommandEncoder;
    autoreleasepool(|_| {
        b.shared.residency.lock().expect("residency lock").refresh();
        let Some(cmd) = b.shared.queue.commandBuffer() else {
            return;
        };
        let Some(blit) = cmd.blitCommandEncoder() else {
            return;
        };
        let scratch = b.touch_scratch();
        blit.fillBuffer_range_value(&scratch.0.raw, NSRange::new(0, 4), 0);
        blit.endEncoding();
        cmd.commit();
        cmd.waitUntilCompleted();
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::{Backend, BufKind, Instance, KernelDef, Lang, TemplateValue, View};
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
        let _ = TemplateValue::Bool(false);
    }
}
