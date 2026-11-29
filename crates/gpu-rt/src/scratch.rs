//! The scratch pool: intermediates are `BufKind::Scratch` buffers leased to a batch (`Backend::keep`) and returned to
//! the pool once the batch has run. Buffers come in power-of-two size classes (at least 4 KiB), or in sixteenths of one
//! ([`ScratchPool::fine`], E5 T10 / EI T21), with bounded smallest-fit reuse (`<= 2×`), optional live-byte cap
//! ([`ScratchPool::fine_capped`], [`ScratchPool::set_cap`]), LRU eviction of stale size classes, and automatic free-list
//! drain on [`GpuError::OverBudget`].

use std::collections::{BTreeMap, VecDeque};
use std::sync::{Arc, Mutex};

use crate::backend::{Backend, BufKind, View};
use crate::elem::Elem;
use crate::error::GpuError;

const MIN_CLASS: u64 = 4096;

struct FreeEntry<B: Backend> {
    buf: B::Buffer,
    epoch: u64,
}

struct PoolState<B: Backend> {
    buckets: BTreeMap<u64, VecDeque<FreeEntry<B>>>,
    live_bytes: u64,
    free_bytes: u64,
    epoch: u64,
    max_bytes: Option<u64>,
}

impl<B: Backend> Default for PoolState<B> {
    fn default() -> Self {
        PoolState {
            buckets: BTreeMap::new(),
            live_bytes: 0,
            free_bytes: 0,
            epoch: 0,
            max_bytes: None,
        }
    }
}

/// Evicts oldest free buffers (lowest `epoch`) until at least `target_reclaim` bytes are freed or `buckets` is empty.
/// Returns total bytes freed; caller must drop `evicted` after releasing the mutex.
fn evict_lru<B: Backend>(
    state: &mut PoolState<B>,
    target_reclaim: u64,
    evicted: &mut Vec<B::Buffer>,
) -> u64 {
    let mut reclaimed = 0u64;
    while reclaimed < target_reclaim {
        let oldest_class = state
            .buckets
            .iter()
            .filter_map(|(&c, q)| q.front().map(|e| (c, e.epoch)))
            .min_by_key(|&(_, ep)| ep)
            .map(|(c, _)| c);
        let Some(class) = oldest_class else {
            break;
        };
        let empty = {
            let q = state
                .buckets
                .get_mut(&class)
                .expect("oldest class came from buckets");
            if let Some(entry) = q.pop_front() {
                state.free_bytes -= class;
                state.live_bytes -= class;
                reclaimed += class;
                evicted.push(entry.buf);
            }
            q.is_empty()
        };
        if empty {
            state.buckets.remove(&class);
        }
    }
    reclaimed
}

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
    state: Arc<Mutex<PoolState<B>>>,
    stats: Arc<Mutex<ScratchStats>>,
    /// Size classes in sixteenths of the next power of two ([`fine_class_of`]) instead of powers of two.
    fine: bool,
}

impl<B: Backend> Clone for ScratchPool<B> {
    fn clone(&self) -> Self {
        ScratchPool {
            state: Arc::clone(&self.state),
            stats: Arc::clone(&self.stats),
            fine: self.fine,
        }
    }
}

/// A leased buffer; dropping it returns the buffer to the pool.
struct Lease<B: Backend> {
    buf: Option<B::Buffer>,
    class: u64,
    state: Arc<Mutex<PoolState<B>>>,
}

impl<B: Backend> Drop for Lease<B> {
    fn drop(&mut self) {
        let Some(b) = self.buf.take() else {
            return;
        };
        let mut evicted = Vec::new();
        if let Ok(mut st) = self.state.lock() {
            st.epoch += 1;
            let ep = st.epoch;
            st.buckets
                .entry(self.class)
                .or_default()
                .push_back(FreeEntry { buf: b, epoch: ep });
            st.free_bytes += self.class;
            if let Some(cap) = st.max_bytes
                && st.live_bytes > cap
            {
                let excess = st.live_bytes - cap;
                evict_lru(&mut st, excess, &mut evicted);
            }
        }
        drop(evicted);
    }
}

pub fn class_of(bytes: u64) -> u64 {
    bytes.max(MIN_CLASS).next_power_of_two()
}

/// Fine size class (at least 4 KiB, rounded up to 1/16 of the next power of two: at most ~12.5% overhead).
pub fn fine_class_of(bytes: u64) -> u64 {
    let b = bytes.max(MIN_CLASS);
    let step = b.next_power_of_two() / 16;
    b.div_ceil(step) * step
}

impl<B: Backend> Default for ScratchPool<B> {
    fn default() -> Self {
        ScratchPool {
            state: Arc::new(Mutex::new(PoolState::default())),
            stats: Arc::new(Mutex::new(ScratchStats::default())),
            fine: false,
        }
    }
}

impl<B: Backend> ScratchPool<B> {
    /// A pool with fine size classes ([`fine_class_of`]) and bounded smallest-fit reuse.
    pub fn fine() -> Self {
        ScratchPool {
            fine: true,
            ..Self::default()
        }
    }

    /// A [`ScratchPool::fine`] pool whose live+free buffers are capped at `max_bytes` via LRU eviction.
    pub fn fine_capped(max_bytes: u64) -> Self {
        ScratchPool {
            state: Arc::new(Mutex::new(PoolState {
                max_bytes: Some(max_bytes),
                ..PoolState::default()
            })),
            stats: Arc::new(Mutex::new(ScratchStats::default())),
            fine: true,
        }
    }

    /// Updates the optional live-byte cap, immediately trimming excess free buffers via LRU outside the lock.
    pub fn set_cap(&self, max_bytes: Option<u64>) {
        let mut evicted = Vec::new();
        {
            let mut st = self.state.lock().expect("scratch lock");
            st.max_bytes = max_bytes;
            if let Some(cap) = max_bytes
                && st.live_bytes > cap
            {
                let excess = st.live_bytes - cap;
                evict_lru(&mut st, excess, &mut evicted);
            }
        }
        drop(evicted);
    }

    /// Total bytes across all buffers currently leased or sitting free in this pool.
    pub fn live_bytes(&self) -> u64 {
        self.state.lock().expect("scratch lock").live_bytes
    }

    /// Bytes currently sitting idle in this pool's free lists.
    pub fn free_bytes(&self) -> u64 {
        self.state.lock().expect("scratch lock").free_bytes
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
        let mut pre_evicted = Vec::new();
        let reused = {
            let mut st = self.state.lock().expect("scratch lock");
            let found = if self.fine {
                let hi = class.saturating_mul(2);
                let fit = st
                    .buckets
                    .range(class..=hi)
                    .find(|(_, q)| !q.is_empty())
                    .map(|(&c, _)| c);
                fit.and_then(|c| {
                    let entry = st.buckets.get_mut(&c).and_then(VecDeque::pop_back)?;
                    if st.buckets.get(&c).is_some_and(VecDeque::is_empty) {
                        st.buckets.remove(&c);
                    }
                    st.free_bytes -= c;
                    Some((entry.buf, c))
                })
            } else {
                let got = st.buckets.get_mut(&class).and_then(VecDeque::pop_back);
                if st.buckets.get(&class).is_some_and(VecDeque::is_empty) {
                    st.buckets.remove(&class);
                }
                got.map(|entry| {
                    st.free_bytes -= class;
                    (entry.buf, class)
                })
            };
            if found.is_none()
                && let Some(cap) = st.max_bytes
                && st.live_bytes.saturating_add(class) > cap
            {
                let need = st.live_bytes.saturating_add(class) - cap;
                evict_lru(&mut st, need, &mut pre_evicted);
            }
            found
        };
        drop(pre_evicted);

        let (buf, buf_class) = match reused {
            Some(got) => {
                self.stats.lock().expect("stats lock").reused += 1;
                got
            }
            None => {
                let buf = match b.alloc(class, BufKind::Scratch) {
                    Ok(buf) => buf,
                    Err(err @ GpuError::OverBudget { .. }) => {
                        let mut evicted = Vec::new();
                        let reclaimed = {
                            let mut st = self.state.lock().expect("scratch lock");
                            evict_lru(&mut st, class, &mut evicted)
                        };
                        drop(evicted);
                        if reclaimed > 0 {
                            b.alloc(class, BufKind::Scratch)?
                        } else {
                            return Err(err);
                        }
                    }
                    Err(e) => return Err(e),
                };
                self.state.lock().expect("scratch lock").live_bytes += class;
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
                state: Arc::clone(&self.state),
            }),
        );
        Ok(View::new(buf, elem, len))
    }

    pub fn stats(&self) -> ScratchStats {
        *self.stats.lock().expect("stats lock")
    }
}
