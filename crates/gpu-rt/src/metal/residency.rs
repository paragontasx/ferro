//! Metal residency sets (following MLX's `resident.cpp`, MIT): buffers spread over sets of
//! at most 5% of the recommended working set (floor 64 MB, at most 31/32 user sets), weights and scratch in separate
//! sets; a buffer over the cap has a set of its own. Each set holds a standing residency request and is attached to the
//! queue. On Metal 4, one queue slot (set #32) is reserved for internal constant-ring buffers so user residency
//! accounting (`residency_sets`, `MemoryStats`) stays untouched.

use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_metal::{
    MTLAllocation, MTLBuffer, MTLDevice, MTLResidencySet, MTLResidencySetDescriptor,
};

use crate::backend::BufKind;
use crate::error::GpuError;

use super::device::{Device, MetalQueue};

const SET_PERCENT: u64 = 5;
const SET_FLOOR: u64 = 64 << 20;

pub(crate) struct Set {
    raw: Retained<ProtocolObject<dyn MTLResidencySet>>,
    pub kind: BufKind,
    pub bytes: u64,
    pub buffers: u64,
    dirty: bool,
}

pub(crate) struct Residency {
    pub sets: Vec<Set>,
    pub cap: u64,
    max_sets: usize,
    any_dirty: bool,
    /// Optional internal residency set (Metal 4 constant-ring buffers), kept separate from user sets.
    internal: Option<Retained<ProtocolObject<dyn MTLResidencySet>>>,
    internal_dirty: bool,
}

// SAFETY: the residency sets are only touched while the owning `Mutex<Residency>` is held, so no two threads use a set
// at once; Metal objects may be used from any thread.
unsafe impl Send for Residency {}

impl Residency {
    pub fn new(device: &Device, queue: &MetalQueue) -> Result<Self, GpuError> {
        let cap = (device.recommendedMaxWorkingSetSize() / 100 * SET_PERCENT).max(SET_FLOOR);
        let (internal, max_sets) = if queue.is_metal4() {
            let desc = MTLResidencySetDescriptor::new();
            let raw = device
                .newResidencySetWithDescriptor_error(&desc)
                .map_err(|_| {
                    GpuError::Unavailable("Metal refused internal residency set".into())
                })?;
            raw.requestResidency();
            queue.add_residency_set(&raw);
            (Some(raw), 31)
        } else {
            (None, 32)
        };
        let mut r = Residency {
            sets: Vec::new(),
            cap,
            max_sets,
            any_dirty: false,
            internal,
            internal_dirty: false,
        };
        // The first set is the scratch pool's for good, made before any buffer so a refusal is the open's.
        r.add_set(device, queue, BufKind::Scratch)
            .ok_or_else(|| GpuError::Unavailable("Metal refused a residency set".into()))?;
        Ok(r)
    }

    fn add_set(&mut self, device: &Device, queue: &MetalQueue, kind: BufKind) -> Option<usize> {
        if self.sets.len() == self.max_sets {
            return None;
        }
        let desc = MTLResidencySetDescriptor::new();
        let raw = device.newResidencySetWithDescriptor_error(&desc).ok()?;
        raw.requestResidency();
        queue.add_residency_set(&raw);
        self.sets.push(Set {
            raw,
            kind,
            bytes: 0,
            buffers: 0,
            dirty: false,
        });
        Some(self.sets.len() - 1)
    }

    /// Pick a residency set: the first set of `kind` that `bytes` fit in; else an emptied set (never set 0), which takes
    /// the kind; else a new one; else the emptiest of the kind, or of all.
    fn choose(&mut self, device: &Device, queue: &MetalQueue, kind: BufKind, bytes: u64) -> usize {
        let mut empty = None;
        let mut emptiest: Option<usize> = None;
        let mut emptiest_any = 0usize;
        for (i, s) in self.sets.iter().enumerate() {
            if s.bytes < self.sets[emptiest_any].bytes {
                emptiest_any = i;
            }
            if i != 0 && s.bytes == 0 && empty.is_none() {
                empty = Some(i);
            }
            if s.kind != kind {
                continue;
            }
            if s.bytes + bytes <= self.cap {
                return i;
            }
            if emptiest.is_none_or(|e| s.bytes < self.sets[e].bytes) {
                emptiest = Some(i);
            }
        }
        if let Some(e) = empty {
            self.sets[e].kind = kind;
            return e;
        }
        if let Some(made) = self.add_set(device, queue, kind) {
            return made;
        }
        emptiest.unwrap_or(emptiest_any)
    }

    /// Adds `buffer` to a user set and returns the set's index.
    pub fn add(
        &mut self,
        device: &Device,
        queue: &MetalQueue,
        kind: BufKind,
        buffer: &ProtocolObject<dyn MTLBuffer>,
        bytes: u64,
    ) -> usize {
        let at = self.choose(device, queue, kind, bytes);
        let set = &mut self.sets[at];
        set.raw.addAllocation(as_allocation(buffer));
        set.bytes += bytes;
        set.buffers += 1;
        set.dirty = true;
        self.any_dirty = true;
        at
    }

    pub fn remove(&mut self, at: usize, buffer: &ProtocolObject<dyn MTLBuffer>, bytes: u64) {
        let set = &mut self.sets[at];
        set.raw.removeAllocation(as_allocation(buffer));
        set.bytes -= bytes;
        set.buffers -= 1;
        set.dirty = true;
        self.any_dirty = true;
    }

    /// Adds an internal runtime buffer (e.g. Metal 4 constant ring) without affecting user accounting.
    pub fn add_internal(&mut self, buffer: &ProtocolObject<dyn MTLBuffer>) {
        if let Some(ref set) = self.internal {
            set.addAllocation(as_allocation(buffer));
            self.internal_dirty = true;
        }
    }

    /// Removes an internal runtime buffer.
    pub fn remove_internal(&mut self, buffer: &ProtocolObject<dyn MTLBuffer>) {
        if let Some(ref set) = self.internal {
            set.removeAllocation(as_allocation(buffer));
            self.internal_dirty = true;
        }
    }

    /// Tells the driver of every change since the last commit (before a command buffer is handed over).
    pub fn commit(&mut self) {
        if self.any_dirty {
            self.any_dirty = false;
            for s in &mut self.sets {
                if s.dirty {
                    s.dirty = false;
                    s.raw.commit();
                }
            }
        }
        if self.internal_dirty {
            self.internal_dirty = false;
            if let Some(ref set) = self.internal {
                set.commit();
            }
        }
    }

    /// Re-asserts residency on every non-empty set (E5P P10 / S7): paired with `touch`'s tiny command buffer on the
    /// queue so macOS Metal/AGX keeps idle buffers wired across idle minutes instead of unwiring them.
    pub fn refresh(&mut self) {
        self.commit();
        for s in &self.sets {
            if s.buffers > 0 {
                s.raw.requestResidency();
            }
        }
        if let Some(ref set) = self.internal {
            set.requestResidency();
        }
    }

    /// Sets that hold at least one buffer.
    pub fn sets_in_use(&self) -> u64 {
        self.sets.iter().filter(|s| s.buffers > 0).count() as u64
    }
}

fn as_allocation(buffer: &ProtocolObject<dyn MTLBuffer>) -> &ProtocolObject<dyn MTLAllocation> {
    ProtocolObject::from_ref(buffer)
}
