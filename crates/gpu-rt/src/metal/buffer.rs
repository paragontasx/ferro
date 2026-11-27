//! Buffers: shared storage, hazard tracking off (R2), each in a residency set by kind (R3), counted per kind.

use std::ptr::NonNull;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_metal::{MTLBuffer, MTLDevice, MTLResourceOptions};

use crate::backend::BufKind;
use crate::error::GpuError;

use super::device::{Device, Queue};
use super::residency::Residency;

/// What every buffer and the backend share: the residency sets and the byte counts.
pub(crate) struct Shared {
    pub device: Retained<Device>,
    pub queue: Retained<Queue>,
    pub residency: Mutex<Residency>,
    pub accounts: Mutex<Accounts>,
    next_id: AtomicU64,
}

#[derive(Default)]
pub(crate) struct Accounts {
    pub weights: u64,
    pub scratch: u64,
    pub buffers: u64,
    pub limit: Option<u64>,
}

impl Shared {
    pub fn new(device: Retained<Device>, queue: Retained<Queue>) -> Result<Self, GpuError> {
        let residency = Residency::new(&device, &queue)?;
        Ok(Shared {
            device,
            queue,
            residency: Mutex::new(residency),
            accounts: Mutex::new(Accounts::default()),
            next_id: AtomicU64::new(1),
        })
    }
}

pub(crate) struct BufferInner {
    pub raw: Retained<ProtocolObject<dyn MTLBuffer>>,
    pub len: u64,
    pub kind: BufKind,
    pub id: u64,
    pub set: usize,
    /// Serializes host reads and writes of the contents (two threads writing one `Sync` buffer would race).
    host: Mutex<()>,
    shared: Arc<Shared>,
}

/// A Metal buffer. Cloning shares it; the last clone's drop takes it out of its residency set and the accounts.
#[derive(Clone)]
pub struct MetalBuffer(pub(crate) Arc<BufferInner>);

// SAFETY: a Metal buffer object may be used from any thread; its contents are only read or written through `read`,
// `write` and the GPU, and the residency bookkeeping in `Drop` runs under `Shared`'s mutexes.
unsafe impl Send for BufferInner {}
// SAFETY: as above; `BufferInner` has no interior mutability of its own.
unsafe impl Sync for BufferInner {}

impl std::fmt::Debug for MetalBuffer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "MetalBuffer#{}({} bytes, {:?}, set {})",
            self.0.id, self.0.len, self.0.kind, self.0.set
        )
    }
}

impl MetalBuffer {
    /// Bytes the buffer holds (as asked; Metal's own length is at least 1).
    pub fn len(&self) -> u64 {
        self.0.len
    }
    pub fn is_empty(&self) -> bool {
        self.0.len == 0
    }
    pub fn kind(&self) -> BufKind {
        self.0.kind
    }
    /// The residency set the buffer is in.
    pub fn set(&self) -> usize {
        self.0.set
    }
    /// A process-unique id (barrier tracking keys on it).
    pub fn id(&self) -> u64 {
        self.0.id
    }

    pub(crate) fn contents(&self) -> NonNull<u8> {
        self.0.raw.contents().cast()
    }

    fn check_range(&self, offset: u64, len: usize) -> Result<(), GpuError> {
        let end = offset
            .checked_add(len as u64)
            .ok_or_else(|| GpuError::Buffer("range overflows".into()))?;
        if end > self.0.len {
            return Err(GpuError::Buffer(format!(
                "bytes {offset}..{end} of a {}-byte buffer",
                self.0.len
            )));
        }
        Ok(())
    }

    pub(crate) fn write(&self, offset: u64, data: &[u8]) -> Result<(), GpuError> {
        self.check_range(offset, data.len())?;
        let _g = self.0.host.lock().expect("host lock");
        // SAFETY: the range was checked against the buffer's length; shared storage is host-visible memory that lives
        // as long as `self`; host accesses through `read`/`write` are serialized by `host`. A GPU pass using the same
        // bytes concurrently is not a Rust data race (the GPU is outside the program's memory model) but gives
        // unspecified bytes: callers write before committing the batches that read them, and read after waiting.
        unsafe {
            std::ptr::copy_nonoverlapping(
                data.as_ptr(),
                self.contents().as_ptr().add(offset as usize),
                data.len(),
            );
        }
        Ok(())
    }

    pub(crate) fn read(&self, offset: u64, out: &mut [u8]) -> Result<(), GpuError> {
        self.check_range(offset, out.len())?;
        let _g = self.0.host.lock().expect("host lock");
        // SAFETY: as in `write`, for reading.
        unsafe {
            std::ptr::copy_nonoverlapping(
                self.contents().as_ptr().add(offset as usize),
                out.as_mut_ptr(),
                out.len(),
            );
        }
        Ok(())
    }
}

/// Shared storage, hazard tracking off: the options given to every Metal buffer.
fn options() -> MTLResourceOptions {
    MTLResourceOptions::StorageModeShared | MTLResourceOptions::HazardTrackingModeUntracked
}

pub(crate) fn alloc(
    shared: &Arc<Shared>,
    bytes: u64,
    kind: BufKind,
) -> Result<MetalBuffer, GpuError> {
    {
        let mut acc = shared.accounts.lock().expect("accounts lock");
        let used = acc.weights + acc.scratch;
        if let Some(limit) = acc.limit
            && used + bytes > limit
        {
            return Err(GpuError::OverBudget {
                asked: bytes,
                used,
                limit,
            });
        }
        // Reserve now so two threads cannot both pass the limit.
        match kind {
            BufKind::Weights => acc.weights += bytes,
            BufKind::Scratch => acc.scratch += bytes,
        }
        acc.buffers += 1;
    }
    let unreserve = || {
        let mut acc = shared.accounts.lock().expect("accounts lock");
        match kind {
            BufKind::Weights => acc.weights -= bytes,
            BufKind::Scratch => acc.scratch -= bytes,
        }
        acc.buffers -= 1;
    };
    let Some(raw) = shared
        .device
        .newBufferWithLength_options(bytes.max(1) as usize, options())
    else {
        unreserve();
        return Err(GpuError::Buffer(format!(
            "Metal refused a {bytes}-byte buffer"
        )));
    };
    // New shared-storage buffers are zero-filled by Metal; the alloc contract says zeroed, so make sure.
    // SAFETY: `contents` points at `max(bytes, 1)` host-visible bytes owned by `raw`.
    unsafe { std::ptr::write_bytes(raw.contents().as_ptr().cast::<u8>(), 0, bytes as usize) };
    let set = shared.residency.lock().expect("residency lock").add(
        &shared.device,
        &shared.queue,
        kind,
        &raw,
        bytes.max(1),
    );
    Ok(MetalBuffer(Arc::new(BufferInner {
        raw,
        len: bytes,
        kind,
        id: shared.next_id.fetch_add(1, Ordering::Relaxed),
        set,
        host: Mutex::new(()),
        shared: Arc::clone(shared),
    })))
}

impl Drop for BufferInner {
    fn drop(&mut self) {
        if let Ok(mut r) = self.shared.residency.lock() {
            r.remove(self.set, &self.raw, self.len.max(1));
        }
        if let Ok(mut acc) = self.shared.accounts.lock() {
            match self.kind {
                BufKind::Weights => acc.weights -= self.len,
                BufKind::Scratch => acc.scratch -= self.len,
            }
            acc.buffers -= 1;
        }
    }
}

pub(crate) fn device_allocated(shared: &Shared) -> u64 {
    shared.device.currentAllocatedSize() as u64
}
