//! The scratch pool: intermediates are `BufKind::Scratch` buffers leased to a batch (`Backend::keep`) and returned to
//! the pool once the batch has run. Buffers come in power-of-two size classes (at least 4 KiB), or in eighths of one
//! ([`ScratchPool::fine`], E5 T10 / EI T21), so a warm path reuses what an earlier batch of the same shapes left and
//! allocates nothing.

use std::collections::HashMap;
use std::sync::{Arc, Mutex};

use crate::backend::{Backend, BufKind, View};
use crate::elem::Elem;
use crate::error::GpuError;

const MIN_CLASS: u64 = 4096;

type Free<B> = Arc<Mutex<HashMap<u64, Vec<<B as Backend>::Buffer>>>>;

/// Pool counters.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ScratchStats {
    /// Buffers the pool has allocated.
    pub allocated: u64,
    /// Bytes of those buffers.
    pub allocated_bytes: u64,
    /// Leases served from a free buffer.
    pub reused: u64,
}

/// Clones share one free list and one set of counters (E2 T1), so `Ops` and `Kernels` may lease from the same pool.
pub struct ScratchPool<B: Backend> {
    free: Free<B>,
    stats: Arc<Mutex<ScratchStats>>,
    /// Size classes in eighths of a power of two ([`fine_class_of`]) instead of powers of two.
    fine: bool,
}

impl<B: Backend> Clone for ScratchPool<B> {
    fn clone(&self) -> Self {
        ScratchPool {
            free: Arc::clone(&self.free),
            stats: Arc::clone(&self.stats),
            fine: self.fine,
        }
    }
}

/// A leased buffer; dropping it returns the buffer to the pool.
struct Lease<B: Backend> {
    buf: Option<B::Buffer>,
    class: u64,
    free: Free<B>,
}

impl<B: Backend> Drop for Lease<B> {
    fn drop(&mut self) {
        if let Some(b) = self.buf.take()
            && let Ok(mut f) = self.free.lock()
        {
            f.entry(self.class).or_default().push(b);
        }
    }
}

pub fn class_of(bytes: u64) -> u64 {
    bytes.max(MIN_CLASS).next_power_of_two()
}

/// Fine size class (at least 4 KiB, rounded up to 1/8 of the power of two below it: at most 12.5% overhead).
pub fn fine_class_of(bytes: u64) -> u64 {
    let b = bytes.max(MIN_CLASS);
    let step = b.next_power_of_two() / 16;
    b.div_ceil(step) * step
}

impl<B: Backend> Default for ScratchPool<B> {
    fn default() -> Self {
        ScratchPool {
            free: Arc::new(Mutex::new(HashMap::new())),
            stats: Arc::new(Mutex::new(ScratchStats::default())),
            fine: false,
        }
    }
}

impl<B: Backend> ScratchPool<B> {
    /// A pool with fine size classes ([`fine_class_of`]) and smallest-fit reuse.
    pub fn fine() -> Self {
        ScratchPool {
            fine: true,
            ..Self::default()
        }
    }

    pub fn class(&self, bytes: u64) -> u64 {
        if self.fine {
            fine_class_of(bytes)
        } else {
            class_of(bytes)
        }
    }

    /// A view of `len` elements of `elem` on a buffer leased to `batch`.
    pub fn view(
        &self,
        b: &B,
        batch: &mut B::Batch,
        elem: Elem,
        len: u64,
    ) -> Result<View<B>, GpuError> {
        let bytes = len * elem.size() as u64;
        let class = self.class(bytes);
        let reused = if self.fine {
            let mut free = self.free.lock().expect("scratch lock");
            let fit = free
                .iter()
                .filter(|(c, v)| **c >= class && !v.is_empty())
                .map(|(c, _)| *c)
                .min();
            fit.and_then(|c| free.get_mut(&c).and_then(Vec::pop).map(|buf| (buf, c)))
        } else {
            self.free
                .lock()
                .expect("scratch lock")
                .get_mut(&class)
                .and_then(Vec::pop)
                .map(|buf| (buf, class))
        };
        let (buf, buf_class) = match reused {
            Some(got) => {
                self.stats.lock().expect("stats lock").reused += 1;
                got
            }
            None => {
                let buf = b.alloc(class, BufKind::Scratch)?;
                let mut st = self.stats.lock().expect("stats lock");
                st.allocated += 1;
                st.allocated_bytes += class;
                (buf, class)
            }
        };
        b.keep(
            batch,
            Box::new(Lease::<B> {
                buf: Some(buf.clone()),
                class: buf_class,
                free: Arc::clone(&self.free),
            }),
        );
        Ok(View::new(buf, elem, len))
    }

    pub fn stats(&self) -> ScratchStats {
        *self.stats.lock().expect("stats lock")
    }
}
