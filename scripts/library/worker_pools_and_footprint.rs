//! The one ForkUnion pool of a run, and the footprint line that a run prints at its end.
//!
//! File: scripts/library/worker_pools_and_footprint.rs
//! Author: Ash Vardanian
//! Date: July 5, 2026

use std::num::NonZeroUsize;
use std::time::Instant;

use anyhow::{Context, Result};
use forkunion::{self as fu, ParallelIteratorExt as _};

/// A pool of `--threads` threads, or of as many as this process may run at once.
pub fn spawn(threads: Option<NonZeroUsize>) -> Result<fu::ThreadPool> {
    let threads = threads.map_or_else(std::thread::available_parallelism, Ok)?;
    Ok(fu::ThreadPool::spawn(&fu::Topology::new()?, threads.get())?)
}

/// The most memory this process has held, as `/proc` prints it.
pub fn peak_memory() -> Result<String> {
    let status = std::fs::read_to_string("/proc/self/status")?;
    let peak = status.lines().find_map(|line| line.strip_prefix("VmHWM:")).context("no VmHWM")?;
    Ok(peak.trim().to_string())
}

/// What a run read and wrote, and when it started. Each worker keeps its own, and the caller adds
/// them up after the pool.
#[derive(Clone, Copy, Debug)]
pub struct Footprint {
    pub read: u64,
    pub written: u64,
    pub start: Instant,
}

impl Footprint {
    pub fn start() -> Self {
        Self { read: 0, written: 0, start: Instant::now() }
    }

    /// Counts what another footprint, such as a worker's, read and wrote.
    pub fn add(&mut self, other: &Footprint) {
        self.read += other.read;
        self.written += other.written;
    }

    /// Prints the run's peak memory, what it read and wrote, and how long it took.
    pub fn print(&self) -> Result<()> {
        println!(
            "footprint\tpeak memory {}\tread {}\twritten {}\t{:.0} s",
            peak_memory()?,
            self.read,
            self.written,
            self.start.elapsed().as_secs_f64()
        );
        Ok(())
    }
}

/// Runs `work` for every index below `count` on the pool, and stops starting calls at the first
/// error.
pub fn try_for_each(pool: &mut fu::ThreadPool, count: usize, work: impl Fn(usize) -> Result<()> + Sync) -> Result<()> {
    let indices = fu::ParallelRange::new(0..count).with_schedule(pool, fu::DynamicScheduler);
    indices.for_each_fallible(|at, _, _| work(at))?
}

/// As `try_for_each`, each call with the scratch of the worker that runs it.
pub fn try_fold<Scratch: Send>(
    pool: &mut fu::ThreadPool,
    count: usize,
    scratch: &mut [Scratch],
    work: impl Fn(&mut Scratch, usize) -> Result<()> + Sync,
) -> Result<()> {
    let indices = fu::ParallelRange::new(0..count).with_schedule(pool, fu::DynamicScheduler);
    indices.fold_with_scratch_fallible(scratch, |scratch, at, _, _| work(scratch, at))?
}

/// As `try_for_each`, each call with one of `items` to change.
pub fn try_for_each_mut<Item: Send>(
    pool: &mut fu::ThreadPool,
    items: &mut [Item],
    work: impl Fn(&mut Item) -> Result<()> + Sync,
) -> Result<()> {
    let items = fu::ParallelSliceMut::new(items).with_schedule(pool, fu::DynamicScheduler);
    items.for_each_fallible(|item, _, _| work(item))?
}

/// What `make` returns for every index below `count`, in their order, each made on the pool.
pub fn map_in_order<Value: Send>(
    pool: &mut fu::ThreadPool,
    count: usize,
    make: impl Fn(usize) -> Value + Sync,
) -> Result<Vec<Value>> {
    let mut made: Vec<Vec<(usize, Value)>> = (0..pool.threads_count()).map(|_| Vec::new()).collect();
    let indices = fu::ParallelRange::new(0..count);
    fu::fold_with_scratch(pool, indices, fu::DynamicScheduler, &mut made, |made, at, _, _| made.push((at, make(at))))?;
    let mut made: Vec<_> = made.into_iter().flatten().collect();
    made.sort_unstable_by_key(|(at, _)| *at);
    Ok(made.into_iter().map(|(_, value)| value).collect())
}
