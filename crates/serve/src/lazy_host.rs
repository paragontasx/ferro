#![forbid(unsafe_code)]
//! Generic lazy-loading and idle-unloading lifecycle host for Ferro models.
//!
//! Keeps HTTP/WebSocket listeners bound with minimal idle RSS while loading model weights
//! on first request, coalescing concurrent cold-start callers, pinning loaded models across
//! active leases, and reclaiming memory once idle past `idle_unload`.

use std::future::Future;
use std::ops::Deref;
use std::pin::Pin;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};
use tokio::sync::{Mutex as AsyncMutex, watch};
use tokio::task::JoinHandle;

/// Boxed async loader future returned by the host's loader factory.
pub type BoxLoadFuture<M> = Pin<Box<dyn Future<Output = Result<M, String>> + Send + 'static>>;

type LoaderFn<M> = dyn Fn() -> BoxLoadFuture<M> + Send + Sync + 'static;

/// Configuration controlling lazy load and idle-unload behavior.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct LazyHostConfig {
    /// If `true`, defer model loading until the first [`LazyModelHost::acquire`] call.
    pub lazy: bool,
    /// If `Some(d)`, drop the loaded model once `active_leases == 0` for at least `d`.
    pub idle_unload: Option<Duration>,
}

impl LazyHostConfig {
    /// Eagerly loaded model that never unloads automatically.
    pub const fn eager() -> Self {
        Self {
            lazy: false,
            idle_unload: None,
        }
    }

    /// Lazily loaded model with an optional idle-unload timeout.
    pub const fn lazy(idle_unload: Option<Duration>) -> Self {
        Self {
            lazy: true,
            idle_unload,
        }
    }
}

/// Snapshot of [`LazyModelHost`] lifecycle state, serializable to JSON for `/health`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct LazyHostStatus {
    pub loaded: bool,
    pub lazy: bool,
    pub idle_unload_secs: Option<u64>,
    pub active_leases: usize,
    pub load_count: u64,
    pub unload_count: u64,
    pub last_error: Option<String>,
}

struct HostState<M> {
    model: Option<Arc<M>>,
    active_leases: usize,
    last_used: Option<Instant>,
    load_count: u64,
    unload_count: u64,
    last_error: Option<String>,
}

impl<M> Default for HostState<M> {
    fn default() -> Self {
        Self {
            model: None,
            active_leases: 0,
            last_used: None,
            load_count: 0,
            unload_count: 0,
            last_error: None,
        }
    }
}

struct HostInner<M> {
    config: LazyHostConfig,
    loader: Box<LoaderFn<M>>,
    state: Mutex<HostState<M>>,
    load_lock: AsyncMutex<()>,
}

impl<M> HostInner<M> {
    fn try_unload_if_idle(&self, now: Instant) -> bool {
        let Some(timeout) = self.config.idle_unload else {
            return false;
        };
        let dropped = {
            let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
            if st.model.is_none() || st.active_leases > 0 {
                return false;
            }
            let Some(last) = st.last_used else {
                return false;
            };
            if now.saturating_duration_since(last) < timeout {
                return false;
            }
            let model = st.model.take();
            if model.is_some() {
                st.unload_count += 1;
            }
            model
        };
        // Drop the model outside `self.state` lock so heavyweight buffer deallocation
        // never blocks `status()` or incoming lease checks.
        let unloaded = dropped.is_some();
        drop(dropped);
        unloaded
    }

    fn force_unload(&self) -> bool {
        let dropped = {
            let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
            if st.model.is_none() || st.active_leases > 0 {
                return false;
            }
            let model = st.model.take();
            if model.is_some() {
                st.unload_count += 1;
            }
            model
        };
        let unloaded = dropped.is_some();
        drop(dropped);
        unloaded
    }

    fn status(&self) -> LazyHostStatus {
        let st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        LazyHostStatus {
            loaded: st.model.is_some(),
            lazy: self.config.lazy,
            idle_unload_secs: self.config.idle_unload.map(|d| d.as_secs()),
            active_leases: st.active_leases,
            load_count: st.load_count,
            unload_count: st.unload_count,
            last_error: st.last_error.clone(),
        }
    }
}

/// Async-safe generic lifecycle host for lazy-loaded, idle-unloaded models.
pub struct LazyModelHost<M> {
    inner: Arc<HostInner<M>>,
}

impl<M> Clone for LazyModelHost<M> {
    fn clone(&self) -> Self {
        Self {
            inner: Arc::clone(&self.inner),
        }
    }
}

impl<M: Send + Sync + 'static> LazyModelHost<M> {
    /// Construct a host with an async loader closure.
    pub fn new<F, Fut>(config: LazyHostConfig, loader: F) -> Self
    where
        F: Fn() -> Fut + Send + Sync + 'static,
        Fut: Future<Output = Result<M, String>> + Send + 'static,
    {
        Self {
            inner: Arc::new(HostInner {
                config,
                loader: Box::new(move || Box::pin(loader())),
                state: Mutex::new(HostState::default()),
                load_lock: AsyncMutex::new(()),
            }),
        }
    }

    /// Construct a host from a synchronous loader closure executed on Tokio's blocking pool.
    pub fn new_blocking<F>(config: LazyHostConfig, loader: F) -> Self
    where
        F: Fn() -> Result<M, String> + Send + Sync + 'static,
    {
        let loader = Arc::new(loader);
        Self::new(config, move || {
            let loader = Arc::clone(&loader);
            async move {
                tokio::task::spawn_blocking(move || loader())
                    .await
                    .map_err(|e| format!("model loader task failed: {e}"))?
            }
        })
    }

    /// Return the configured [`LazyHostConfig`].
    pub fn config(&self) -> LazyHostConfig {
        self.inner.config
    }

    /// Acquire an RAII lease on the hosted model, loading it on demand if unloaded.
    ///
    /// Concurrent cold-start callers coalesce behind a single load so the loader only runs once.
    pub async fn acquire(&self) -> Result<ModelLease<M>, String> {
        // Fast path: model is already resident.
        {
            let mut st = self.inner.state.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(model) = st.model.as_ref() {
                let model = Arc::clone(model);
                st.active_leases += 1;
                st.last_used = Some(Instant::now());
                return Ok(ModelLease {
                    model: Some(model),
                    inner: Arc::clone(&self.inner),
                });
            }
        }

        // Slow path: serialize cold-start loading so concurrent callers coalesce.
        let _load_guard = self.inner.load_lock.lock().await;

        // Re-check after acquiring `load_lock` in case a peer just finished loading.
        {
            let mut st = self.inner.state.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(model) = st.model.as_ref() {
                let model = Arc::clone(model);
                st.active_leases += 1;
                st.last_used = Some(Instant::now());
                return Ok(ModelLease {
                    model: Some(model),
                    inner: Arc::clone(&self.inner),
                });
            }
        }

        match (self.inner.loader)().await {
            Ok(loaded) => {
                let model = Arc::new(loaded);
                let mut st = self.inner.state.lock().unwrap_or_else(|e| e.into_inner());
                st.model = Some(Arc::clone(&model));
                st.active_leases += 1;
                st.last_used = Some(Instant::now());
                st.load_count += 1;
                st.last_error = None;
                Ok(ModelLease {
                    model: Some(model),
                    inner: Arc::clone(&self.inner),
                })
            }
            Err(err) => {
                let mut st = self.inner.state.lock().unwrap_or_else(|e| e.into_inner());
                st.last_error = Some(err.clone());
                Err(err)
            }
        }
    }

    /// Preload the model if `config.lazy` is `false` (no-op when `config.lazy` is `true`).
    pub async fn warm_if_eager(&self) -> Result<(), String> {
        if self.inner.config.lazy {
            return Ok(());
        }
        let lease = self.acquire().await?;
        drop(lease);
        Ok(())
    }

    /// Drop the hosted `Arc<M>` if and only if `active_leases == 0` and the elapsed time
    /// since `last_used` is `>= idle_unload`.
    ///
    /// Returns `true` if a loaded model was unloaded.
    pub fn try_unload_if_idle(&self, now: Instant) -> bool {
        self.inner.try_unload_if_idle(now)
    }

    /// Immediately unload the hosted model if `active_leases == 0`, ignoring `idle_unload`.
    ///
    /// Returns `true` if a loaded model was unloaded.
    pub fn force_unload(&self) -> bool {
        self.inner.force_unload()
    }

    /// Spawn a background reaper task that periodically calls [`Self::try_unload_if_idle`]
    /// until `shutdown_rx` signals `true` or its sender is dropped.
    pub fn spawn_reaper(
        &self,
        poll_interval: Duration,
        mut shutdown_rx: watch::Receiver<bool>,
    ) -> JoinHandle<()> {
        let inner = Arc::clone(&self.inner);
        let interval = poll_interval.max(Duration::from_millis(1));
        tokio::spawn(async move {
            let mut ticker = tokio::time::interval(interval);
            ticker.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
            loop {
                if *shutdown_rx.borrow() {
                    break;
                }
                tokio::select! {
                    _ = ticker.tick() => {
                        inner.try_unload_if_idle(Instant::now());
                    }
                    changed = shutdown_rx.changed() => {
                        if changed.is_err() || *shutdown_rx.borrow() {
                            break;
                        }
                    }
                }
            }
        })
    }

    /// Return a point-in-time status snapshot suitable for `/health`.
    pub fn status(&self) -> LazyHostStatus {
        self.inner.status()
    }
}

/// RAII lease keeping a hosted model pinned in memory for the duration of a request or session.
///
/// Dropping the lease releases its `Arc<M>` reference, decrements `active_leases`, and
/// refreshes `last_used`.
pub struct ModelLease<M> {
    model: Option<Arc<M>>,
    inner: Arc<HostInner<M>>,
}

impl<M> ModelLease<M> {
    /// Borrow the underlying model.
    pub fn get(&self) -> &M {
        self.model
            .as_deref()
            .expect("ModelLease holds an Arc<M> until Drop")
    }
}

impl<M> Deref for ModelLease<M> {
    type Target = M;

    fn deref(&self) -> &Self::Target {
        self.get()
    }
}

impl<M> AsRef<M> for ModelLease<M> {
    fn as_ref(&self) -> &M {
        self.get()
    }
}

impl<M> Drop for ModelLease<M> {
    fn drop(&mut self) {
        // Release this lease's `Arc<M>` before decrementing `active_leases`, so that once
        // `active_leases` hits 0 the host holds the sole remaining `Arc<M>` and an immediate
        // `try_unload_if_idle` synchronously drops `M`.
        let _ = self.model.take();
        let mut st = self.inner.state.lock().unwrap_or_else(|e| e.into_inner());
        st.active_leases = st.active_leases.saturating_sub(1);
        st.last_used = Some(Instant::now());
    }
}
