//! Async streaming load: thread-pool job queue + residency handoff.
//!
//! Real pieces: a worker pool with priority scheduling (FIFO within a
//! priority), queued-job cancellation, cooperative running-job
//! cancellation, backpressure (bounded queue, low-priority rejection),
//! and a residency store with a byte budget, LRU eviction, pinning, and
//! a per-frame handoff budget so uploads don't hitch the main thread.
//!
//! Tier knobs: [`StreamConfig::for_tier`] — worker count, queue depth,
//! residency budget, per-frame handoff bytes/items.
//!
//! Honest limits:
//! - Jobs are `FnOnce` closures returning bytes; there is no async runtime,
//!   no io_uring, and no GPU upload — the handoff hands bytes to the
//!   caller on its thread, the caller uploads.
//! - Cancellation of a running job is cooperative: a job that never
//!   checks its token runs to completion.
//! - Residency accounting is by declared byte length; no compression or
//!   GPU-memory measurement.

use crate::tier_cost::{FrameCost, Tier};
use std::collections::{HashMap, VecDeque};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex};

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum Priority {
    Low = 0,
    Normal = 1,
    High = 2,
    Critical = 3,
}

#[derive(Debug, Clone, Copy)]
pub struct StreamConfig {
    pub workers: usize,
    pub max_queued: usize,
    pub residency_budget_bytes: usize,
    pub handoff_bytes_per_frame: usize,
    pub handoff_items_per_frame: usize,
}

impl StreamConfig {
    pub fn for_tier(tier: Tier) -> Self {
        match tier {
            Tier::Low => Self {
                workers: 1,
                max_queued: 64,
                residency_budget_bytes: 64 * 1024 * 1024,
                handoff_bytes_per_frame: 1 * 1024 * 1024,
                handoff_items_per_frame: 4,
            },
            Tier::Medium => Self {
                workers: 2,
                max_queued: 256,
                residency_budget_bytes: 256 * 1024 * 1024,
                handoff_bytes_per_frame: 4 * 1024 * 1024,
                handoff_items_per_frame: 16,
            },
            Tier::High => Self {
                workers: 4,
                max_queued: 1024,
                residency_budget_bytes: 512 * 1024 * 1024,
                handoff_bytes_per_frame: 16 * 1024 * 1024,
                handoff_items_per_frame: 64,
            },
            Tier::Ultra => Self {
                workers: 8,
                max_queued: 4096,
                residency_budget_bytes: 1024 * 1024 * 1024,
                handoff_bytes_per_frame: 64 * 1024 * 1024,
                handoff_items_per_frame: 256,
            },
        }
    }
}

#[derive(Clone)]
pub struct CancelToken(Arc<AtomicBool>);

impl CancelToken {
    pub fn is_cancelled(&self) -> bool {
        self.0.load(Ordering::Relaxed)
    }
    fn cancel(&self) {
        self.0.store(true, Ordering::Relaxed);
    }
}

pub type JobId = u64;
pub type JobResult = Result<Vec<u8>, String>;

struct QueuedJob {
    id: JobId,
    key: String,
    priority: Priority,
    seq: u64,
    token: CancelToken,
    work: Box<dyn FnOnce(&CancelToken) -> JobResult + Send>,
}

#[derive(Debug, Clone, PartialEq)]
pub enum Completion {
    Done {
        id: JobId,
        key: String,
        bytes: Vec<u8>,
    },
    Failed {
        id: JobId,
        key: String,
        error: String,
    },
    Cancelled {
        id: JobId,
        key: String,
    },
}

impl Completion {
    pub fn key(&self) -> &str {
        match self {
            Completion::Done { key, .. }
            | Completion::Failed { key, .. }
            | Completion::Cancelled { key, .. } => key,
        }
    }
}

struct Inner {
    queue: Vec<QueuedJob>,
    completions: VecDeque<Completion>,
    tokens: HashMap<JobId, CancelToken>,
    shutdown: bool,
    next_seq: u64,
}

#[derive(Debug, Clone, Default)]
pub struct StreamStats {
    pub submitted: u64,
    pub rejected_backpressure: u64,
    pub completed: u64,
    pub failed: u64,
    pub cancelled_queued: u64,
    pub cancelled_running: u64,
}

pub struct JobPool {
    inner: Arc<(Mutex<Inner>, Condvar)>,
    workers: Vec<std::thread::JoinHandle<()>>,
    next_id: AtomicU64,
    config: StreamConfig,
    pub stats: Arc<Mutex<StreamStats>>,
}

#[derive(Debug, PartialEq)]
pub enum SubmitError {
    /// Queue full and job priority too low to evict anything.
    Backpressure,
    Shutdown,
}

impl JobPool {
    pub fn new(config: StreamConfig) -> JobPool {
        let inner = Arc::new((
            Mutex::new(Inner {
                queue: Vec::new(),
                completions: VecDeque::new(),
                tokens: HashMap::new(),
                shutdown: false,
                next_seq: 0,
            }),
            Condvar::new(),
        ));
        let stats = Arc::new(Mutex::new(StreamStats::default()));
        let mut workers = Vec::new();
        for _ in 0..config.workers.max(1) {
            let inner = inner.clone();
            let stats = stats.clone();
            workers.push(std::thread::spawn(move || loop {
                let job = {
                    let (lock, cvar) = &*inner;
                    let mut state = lock.lock().unwrap();
                    loop {
                        if let Some(job) = pop_highest(&mut state.queue) {
                            break Some(job);
                        }
                        if state.shutdown {
                            break None;
                        }
                        state = cvar.wait(state).unwrap();
                    }
                };
                let Some(job) = job else { return };
                let completion = if job.token.is_cancelled() {
                    stats.lock().unwrap().cancelled_queued += 1;
                    Completion::Cancelled {
                        id: job.id,
                        key: job.key.clone(),
                    }
                } else {
                    match (job.work)(&job.token) {
                        Ok(bytes) => {
                            if job.token.is_cancelled() {
                                stats.lock().unwrap().cancelled_running += 1;
                                Completion::Cancelled {
                                    id: job.id,
                                    key: job.key.clone(),
                                }
                            } else {
                                stats.lock().unwrap().completed += 1;
                                Completion::Done {
                                    id: job.id,
                                    key: job.key.clone(),
                                    bytes,
                                }
                            }
                        }
                        Err(e) => {
                            if job.token.is_cancelled() {
                                stats.lock().unwrap().cancelled_running += 1;
                                Completion::Cancelled {
                                    id: job.id,
                                    key: job.key.clone(),
                                }
                            } else {
                                stats.lock().unwrap().failed += 1;
                                Completion::Failed {
                                    id: job.id,
                                    key: job.key.clone(),
                                    error: e,
                                }
                            }
                        }
                    }
                };
                let (lock, _) = &*inner;
                let mut state = lock.lock().unwrap();
                state.tokens.remove(&job.id);
                state.completions.push_back(completion);
            }));
        }
        JobPool {
            inner,
            workers,
            next_id: AtomicU64::new(1),
            config,
            stats,
        }
    }

    pub fn submit<F>(
        &self,
        key: impl Into<String>,
        priority: Priority,
        work: F,
    ) -> Result<JobId, SubmitError>
    where
        F: FnOnce(&CancelToken) -> JobResult + Send + 'static,
    {
        let (lock, cvar) = &*self.inner;
        let mut state = lock.lock().unwrap();
        if state.shutdown {
            return Err(SubmitError::Shutdown);
        }
        if state.queue.len() >= self.config.max_queued {
            // Backpressure: a higher-priority job may evict the
            // lowest-priority, oldest queued job (which completes as
            // Cancelled so waiters are not left hanging).
            let evictable = state
                .queue
                .iter()
                .enumerate()
                .filter(|(_, j)| j.priority < priority)
                .min_by_key(|(_, j)| (j.priority, std::cmp::Reverse(j.seq)))
                .map(|(i, _)| i);
            match evictable {
                Some(idx) => {
                    let evicted = state.queue.remove(idx);
                    evicted.token.cancel();
                    state.tokens.remove(&evicted.id);
                    state.completions.push_back(Completion::Cancelled {
                        id: evicted.id,
                        key: evicted.key,
                    });
                    self.stats.lock().unwrap().cancelled_queued += 1;
                }
                None => {
                    self.stats.lock().unwrap().rejected_backpressure += 1;
                    return Err(SubmitError::Backpressure);
                }
            }
        }
        let id = self.next_id.fetch_add(1, Ordering::Relaxed);
        let token = CancelToken(Arc::new(AtomicBool::new(false)));
        state.next_seq += 1;
        let seq = state.next_seq;
        state.tokens.insert(id, token.clone());
        state.queue.push(QueuedJob {
            id,
            key: key.into(),
            priority,
            seq,
            token,
            work: Box::new(work),
        });
        self.stats.lock().unwrap().submitted += 1;
        cvar.notify_one();
        Ok(id)
    }

    /// Cancel a queued or running job. Returns false if unknown/finished.
    pub fn cancel(&self, id: JobId) -> bool {
        let (lock, _) = &*self.inner;
        let state = lock.lock().unwrap();
        match state.tokens.get(&id) {
            Some(token) => {
                token.cancel();
                true
            }
            None => false,
        }
    }

    pub fn queued_len(&self) -> usize {
        self.inner.0.lock().unwrap().queue.len()
    }

    /// Drain completions (call on the main thread each frame).
    pub fn drain_completions(&self) -> Vec<Completion> {
        let (lock, _) = &*self.inner;
        let mut state = lock.lock().unwrap();
        state.completions.drain(..).collect()
    }

    pub fn shutdown(mut self) {
        {
            let (lock, cvar) = &*self.inner;
            let mut state = lock.lock().unwrap();
            state.shutdown = true;
            cvar.notify_all();
        }
        for w in self.workers.drain(..) {
            let _ = w.join();
        }
    }
}

impl Drop for JobPool {
    fn drop(&mut self) {
        let (lock, cvar) = &*self.inner;
        if let Ok(mut state) = lock.lock() {
            state.shutdown = true;
            cvar.notify_all();
        }
        for w in self.workers.drain(..) {
            let _ = w.join();
        }
    }
}

fn pop_highest(queue: &mut Vec<QueuedJob>) -> Option<QueuedJob> {
    if queue.is_empty() {
        return None;
    }
    // Highest priority, then lowest seq (FIFO within priority).
    let mut best = 0;
    for i in 1..queue.len() {
        let (a, b) = (&queue[i], &queue[best]);
        if a.priority > b.priority || (a.priority == b.priority && a.seq < b.seq) {
            best = i;
        }
    }
    Some(queue.remove(best))
}

// ---------- residency ----------

struct Resident {
    bytes: Vec<u8>,
    last_used_tick: u64,
    pinned: bool,
}

#[derive(Debug, Clone, Default)]
pub struct ResidencyStats {
    pub admitted: u64,
    pub evicted: u64,
    pub evicted_bytes: u64,
    pub rejected_oversize: u64,
    pub hits: u64,
    pub misses: u64,
}

/// Byte-budgeted LRU residency store with pinning. Completed loads are
/// admitted here; the frame handoff meters how much becomes resident
/// per frame.
pub struct ResidencyStore {
    budget_bytes: usize,
    used_bytes: usize,
    entries: HashMap<String, Resident>,
    tick: u64,
    pub stats: ResidencyStats,
    pub cost: FrameCost,
}

impl ResidencyStore {
    pub fn new(budget_bytes: usize) -> Self {
        Self {
            budget_bytes,
            used_bytes: 0,
            entries: HashMap::new(),
            tick: 0,
            stats: ResidencyStats::default(),
            cost: FrameCost::new(),
        }
    }

    pub fn used_bytes(&self) -> usize {
        self.used_bytes
    }
    pub fn budget_bytes(&self) -> usize {
        self.budget_bytes
    }
    pub fn contains(&self, key: &str) -> bool {
        self.entries.contains_key(key)
    }
    pub fn len(&self) -> usize {
        self.entries.len()
    }
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    pub fn set_budget(&mut self, budget_bytes: usize) {
        self.budget_bytes = budget_bytes;
        self.evict_to_budget();
    }

    pub fn pin(&mut self, key: &str, pinned: bool) -> bool {
        match self.entries.get_mut(key) {
            Some(e) => {
                e.pinned = pinned;
                true
            }
            None => false,
        }
    }

    pub fn get(&mut self, key: &str) -> Option<&[u8]> {
        self.tick += 1;
        let tick = self.tick;
        match self.entries.get_mut(key) {
            Some(e) => {
                e.last_used_tick = tick;
                self.stats.hits += 1;
                Some(&e.bytes)
            }
            None => {
                self.stats.misses += 1;
                None
            }
        }
    }

    /// Admit bytes under `key`, evicting LRU unpinned entries as needed.
    /// Returns false (and stores nothing) if the item alone exceeds the
    /// budget or pinned entries leave no room.
    pub fn admit(&mut self, key: impl Into<String>, bytes: Vec<u8>) -> bool {
        let key = key.into();
        self.cost.add_items(1);
        self.cost.add_bytes(bytes.len() as u64);
        if bytes.len() > self.budget_bytes {
            self.stats.rejected_oversize += 1;
            return false;
        }
        if let Some(old) = self.entries.remove(&key) {
            self.used_bytes -= old.bytes.len();
        }
        // Evict until it fits.
        while self.used_bytes + bytes.len() > self.budget_bytes {
            let victim = self
                .entries
                .iter()
                .filter(|(_, e)| !e.pinned)
                .min_by_key(|(_, e)| e.last_used_tick)
                .map(|(k, _)| k.clone());
            match victim {
                Some(k) => {
                    let e = self.entries.remove(&k).unwrap();
                    self.used_bytes -= e.bytes.len();
                    self.stats.evicted += 1;
                    self.stats.evicted_bytes += e.bytes.len() as u64;
                }
                None => {
                    self.stats.rejected_oversize += 1;
                    return false;
                }
            }
        }
        self.tick += 1;
        self.used_bytes += bytes.len();
        self.entries.insert(
            key,
            Resident {
                bytes,
                last_used_tick: self.tick,
                pinned: false,
            },
        );
        self.stats.admitted += 1;
        true
    }

    fn evict_to_budget(&mut self) {
        while self.used_bytes > self.budget_bytes {
            let victim = self
                .entries
                .iter()
                .filter(|(_, e)| !e.pinned)
                .min_by_key(|(_, e)| e.last_used_tick)
                .map(|(k, _)| k.clone());
            match victim {
                Some(k) => {
                    let e = self.entries.remove(&k).unwrap();
                    self.used_bytes -= e.bytes.len();
                    self.stats.evicted += 1;
                    self.stats.evicted_bytes += e.bytes.len() as u64;
                }
                None => break, // pinned entries may exceed a shrunk budget
            }
        }
    }

    pub fn remove(&mut self, key: &str) -> bool {
        match self.entries.remove(key) {
            Some(e) => {
                self.used_bytes -= e.bytes.len();
                true
            }
            None => false,
        }
    }
}

/// Meters completed loads into residency: at most the tier's byte/item
/// budget per frame, leftovers stay queued for the next frame.
pub struct HandoffQueue {
    pending: VecDeque<Completion>,
    config: StreamConfig,
}

impl HandoffQueue {
    pub fn new(config: StreamConfig) -> Self {
        Self {
            pending: VecDeque::new(),
            config,
        }
    }
    pub fn push(&mut self, completions: Vec<Completion>) {
        self.pending.extend(completions);
    }
    pub fn pending_len(&self) -> usize {
        self.pending.len()
    }

    /// Process one frame's worth. Returns (admitted keys, failures).
    /// A single item larger than the frame byte budget is still admitted
    /// if it is first in line (otherwise it would starve forever); it
    /// consumes the whole frame.
    pub fn poll_frame(
        &mut self,
        residency: &mut ResidencyStore,
        cost: &mut FrameCost,
    ) -> (Vec<String>, Vec<(String, String)>) {
        let mut admitted = Vec::new();
        let mut failures = Vec::new();
        let mut bytes_this_frame = 0usize;
        let mut items_this_frame = 0usize;
        while let Some(front) = self.pending.front() {
            if items_this_frame >= self.config.handoff_items_per_frame {
                break;
            }
            let item_bytes = match front {
                Completion::Done { bytes, .. } => bytes.len(),
                _ => 0,
            };
            if items_this_frame > 0
                && bytes_this_frame + item_bytes > self.config.handoff_bytes_per_frame
            {
                break;
            }
            let completion = self.pending.pop_front().unwrap();
            items_this_frame += 1;
            bytes_this_frame += item_bytes;
            cost.add_items(1);
            cost.add_bytes(item_bytes as u64);
            match completion {
                Completion::Done { key, bytes, .. } => {
                    if residency.admit(key.clone(), bytes) {
                        admitted.push(key);
                    } else {
                        failures.push((key, "residency rejected (oversize/pinned)".into()));
                    }
                }
                Completion::Failed { key, error, .. } => failures.push((key, error)),
                Completion::Cancelled { key, .. } => failures.push((key, "cancelled".into())),
            }
        }
        (admitted, failures)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicUsize;
    use std::time::Duration;

    fn wait_completions(pool: &JobPool, n: usize) -> Vec<Completion> {
        let mut all = Vec::new();
        let start = std::time::Instant::now();
        while all.len() < n && start.elapsed() < Duration::from_secs(5) {
            all.extend(pool.drain_completions());
            if all.len() < n {
                std::thread::sleep(Duration::from_millis(2));
            }
        }
        all
    }

    #[test]
    fn priority_order_with_single_worker() {
        let mut cfg = StreamConfig::for_tier(Tier::Low);
        cfg.workers = 1;
        let pool = JobPool::new(cfg);
        // Gate job occupies the worker while others queue.
        let gate = Arc::new(AtomicBool::new(false));
        let gate2 = gate.clone();
        pool.submit("gate", Priority::Critical, move |_| {
            while !gate2.load(Ordering::Relaxed) {
                std::thread::sleep(Duration::from_millis(1));
            }
            Ok(vec![])
        })
        .unwrap();
        std::thread::sleep(Duration::from_millis(30));
        let order = Arc::new(Mutex::new(Vec::<&'static str>::new()));
        for (name, prio) in [
            ("low", Priority::Low),
            ("normal", Priority::Normal),
            ("critical", Priority::Critical),
            ("high", Priority::High),
            ("normal2", Priority::Normal),
        ] {
            let order = order.clone();
            pool.submit(name, prio, move |_| {
                order.lock().unwrap().push(name);
                Ok(vec![1])
            })
            .unwrap();
        }
        gate.store(true, Ordering::Relaxed);
        let completions = wait_completions(&pool, 6);
        assert_eq!(completions.len(), 6);
        assert_eq!(
            *order.lock().unwrap(),
            vec!["critical", "high", "normal", "normal2", "low"]
        );
        pool.shutdown();
    }

    #[test]
    fn cancel_queued_job() {
        let mut cfg = StreamConfig::for_tier(Tier::Low);
        cfg.workers = 1;
        let pool = JobPool::new(cfg);
        let gate = Arc::new(AtomicBool::new(false));
        let gate2 = gate.clone();
        pool.submit("gate", Priority::Critical, move |_| {
            while !gate2.load(Ordering::Relaxed) {
                std::thread::sleep(Duration::from_millis(1));
            }
            Ok(vec![])
        })
        .unwrap();
        std::thread::sleep(Duration::from_millis(30));
        let victim = pool
            .submit("victim", Priority::Normal, |_| Ok(vec![9]))
            .unwrap();
        assert!(pool.cancel(victim));
        assert!(!pool.cancel(999_999));
        gate.store(true, Ordering::Relaxed);
        let completions = wait_completions(&pool, 2);
        assert!(completions.iter().any(|c| matches!(
            c,
            Completion::Cancelled { key, .. } if key == "victim"
        )));
        pool.shutdown();
    }

    #[test]
    fn cancel_running_cooperative_job() {
        let pool = JobPool::new(StreamConfig::for_tier(Tier::Medium));
        let started = Arc::new(AtomicBool::new(false));
        let started2 = started.clone();
        let id = pool
            .submit("long", Priority::Normal, move |token| {
                started2.store(true, Ordering::Relaxed);
                for _ in 0..1000 {
                    if token.is_cancelled() {
                        return Err("cancelled by token".into());
                    }
                    std::thread::sleep(Duration::from_millis(2));
                }
                Ok(vec![1])
            })
            .unwrap();
        while !started.load(Ordering::Relaxed) {
            std::thread::sleep(Duration::from_millis(1));
        }
        assert!(pool.cancel(id));
        let completions = wait_completions(&pool, 1);
        assert!(matches!(&completions[0], Completion::Cancelled { key, .. } if key == "long"));
        pool.shutdown();
    }

    #[test]
    fn backpressure_rejects_low_and_evicts_for_critical() {
        let mut cfg = StreamConfig::for_tier(Tier::Low);
        cfg.workers = 1;
        cfg.max_queued = 2;
        let pool = JobPool::new(cfg);
        let gate = Arc::new(AtomicBool::new(false));
        let gate2 = gate.clone();
        pool.submit("gate", Priority::Critical, move |_| {
            while !gate2.load(Ordering::Relaxed) {
                std::thread::sleep(Duration::from_millis(1));
            }
            Ok(vec![])
        })
        .unwrap();
        std::thread::sleep(Duration::from_millis(30));
        pool.submit("low1", Priority::Low, |_| Ok(vec![])).unwrap();
        pool.submit("low2", Priority::Low, |_| Ok(vec![])).unwrap();
        // Queue full (2): another Low is rejected...
        assert_eq!(
            pool.submit("low3", Priority::Low, |_| Ok(vec![])),
            Err(SubmitError::Backpressure)
        );
        // ...but Critical evicts a Low.
        pool.submit("crit", Priority::Critical, |_| Ok(vec![]))
            .unwrap();
        gate.store(true, Ordering::Relaxed);
        let completions = wait_completions(&pool, 4);
        assert_eq!(completions.len(), 4);
        assert!(completions
            .iter()
            .any(|c| matches!(c, Completion::Cancelled { .. })));
        assert!(completions
            .iter()
            .any(|c| matches!(c, Completion::Done { key, .. } if key == "crit")));
        pool.shutdown();
    }

    #[test]
    fn failed_job_reports_error() {
        let pool = JobPool::new(StreamConfig::for_tier(Tier::Medium));
        pool.submit("bad", Priority::Normal, |_| Err("disk gone".into()))
            .unwrap();
        let completions = wait_completions(&pool, 1);
        assert!(matches!(
            &completions[0],
            Completion::Failed { error, .. } if error == "disk gone"
        ));
        pool.shutdown();
    }

    #[test]
    fn many_jobs_all_complete() {
        let pool = JobPool::new(StreamConfig::for_tier(Tier::High));
        let counter = Arc::new(AtomicUsize::new(0));
        for i in 0..100 {
            let counter = counter.clone();
            pool.submit(format!("job{i}"), Priority::Normal, move |_| {
                counter.fetch_add(1, Ordering::Relaxed);
                Ok(vec![i as u8])
            })
            .unwrap();
        }
        let completions = wait_completions(&pool, 100);
        assert_eq!(completions.len(), 100);
        assert_eq!(counter.load(Ordering::Relaxed), 100);
        pool.shutdown();
    }

    #[test]
    fn residency_lru_eviction_and_pinning() {
        let mut store = ResidencyStore::new(100);
        assert!(store.admit("a", vec![0; 40]));
        assert!(store.admit("b", vec![0; 40]));
        assert!(store.get("a").is_some()); // a now most-recent
        assert!(store.admit("c", vec![0; 40])); // evicts b (LRU)
        assert!(store.contains("a"));
        assert!(!store.contains("b"));
        assert!(store.contains("c"));
        assert_eq!(store.used_bytes(), 80);
        // Pin a and c; admitting d must fail (no evictable room).
        store.pin("a", true);
        store.pin("c", true);
        assert!(!store.admit("d", vec![0; 40]));
        // Oversize single item rejected.
        assert!(!store.admit("huge", vec![0; 101]));
        assert_eq!(store.stats.rejected_oversize, 2);
    }

    #[test]
    fn residency_replace_and_budget_shrink() {
        let mut store = ResidencyStore::new(100);
        store.admit("a", vec![0; 60]);
        store.admit("a", vec![0; 30]); // replace, not double-count
        assert_eq!(store.used_bytes(), 30);
        store.admit("b", vec![0; 60]);
        store.set_budget(50);
        assert!(store.used_bytes() <= 50);
        assert!(store.get("missing").is_none());
        assert_eq!(store.stats.misses, 1);
    }

    #[test]
    fn handoff_meters_bytes_per_frame() {
        let mut cfg = StreamConfig::for_tier(Tier::Low);
        cfg.handoff_bytes_per_frame = 100;
        cfg.handoff_items_per_frame = 10;
        let mut handoff = HandoffQueue::new(cfg);
        let mut residency = ResidencyStore::new(10_000);
        let mk = |id: u64, key: &str, n: usize| Completion::Done {
            id,
            key: key.into(),
            bytes: vec![0; n],
        };
        handoff.push(vec![mk(1, "a", 60), mk(2, "b", 60), mk(3, "c", 10)]);
        let mut cost = FrameCost::new();
        let (admitted, _) = handoff.poll_frame(&mut residency, &mut cost);
        assert_eq!(admitted, vec!["a".to_string()]); // 60 + 60 > 100
        let (admitted, _) = handoff.poll_frame(&mut residency, &mut cost);
        assert_eq!(admitted, vec!["b".to_string(), "c".to_string()]);
        assert_eq!(handoff.pending_len(), 0);
    }

    #[test]
    fn handoff_oversize_first_item_does_not_starve() {
        let mut cfg = StreamConfig::for_tier(Tier::Low);
        cfg.handoff_bytes_per_frame = 10;
        let mut handoff = HandoffQueue::new(cfg);
        let mut residency = ResidencyStore::new(10_000);
        handoff.push(vec![Completion::Done {
            id: 1,
            key: "big".into(),
            bytes: vec![0; 500],
        }]);
        let mut cost = FrameCost::new();
        let (admitted, failures) = handoff.poll_frame(&mut residency, &mut cost);
        assert_eq!(admitted, vec!["big".to_string()]);
        assert!(failures.is_empty());
    }

    #[test]
    fn tier_configs_scale() {
        assert!(
            StreamConfig::for_tier(Tier::Low).workers < StreamConfig::for_tier(Tier::Ultra).workers
        );
        assert!(
            StreamConfig::for_tier(Tier::Low).residency_budget_bytes
                < StreamConfig::for_tier(Tier::Ultra).residency_budget_bytes
        );
    }
}
