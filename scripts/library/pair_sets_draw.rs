//! A random draw of distinct pairs that never holds much more than it keeps.
//!
//! File: scripts/library/pair_sets_draw.rs
//! Author: Ash Vardanian
//! Date: December 27, 2026

use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering::Relaxed};

use stringzilla::hash_with_seed;

const SEED: u64 = 20_261_227;
/// Shorter texts, in characters, say too little to be told apart.
const SHORTEST: usize = 12;

pub struct Pair {
    /// Orders the draw, so it is random by content and equal pairs are neighbours.
    rank: u64,
    pub anchor: String,
    pub positive: String,
}

pub struct Draw {
    limit: usize,
    /// Pairs of this rank or more are not among the first `limit`.
    threshold: AtomicU64,
    pairs: Mutex<Vec<Pair>>,
    pub offered: AtomicUsize,
    pub refused: AtomicUsize,
}

pub fn rank(texts: &[&str]) -> u64 {
    texts.iter().fold(SEED, |seed, text| hash_with_seed(text, seed))
}

fn keep_first(pairs: &mut Vec<Pair>, limit: usize) {
    pairs.sort_unstable_by_key(|pair| pair.rank);
    pairs.dedup_by_key(|pair| pair.rank);
    pairs.truncate(limit);
}

impl Draw {
    pub fn new(limit: usize) -> Self {
        Self {
            limit,
            threshold: AtomicU64::new(u64::MAX),
            pairs: Mutex::new(Vec::new()),
            offered: AtomicUsize::new(0),
            refused: AtomicUsize::new(0),
        }
    }

    /// Keeps the pairs that may still be drawn, without the ones that are too short or hold one
    /// text twice.
    pub fn offer<'a>(&self, pairs: impl Iterator<Item = (&'a str, &'a str)>) {
        let (mut offered, mut refused) = (0, 0);
        let mut kept = Vec::new();
        for (anchor, positive) in pairs {
            let (anchor, positive) = (anchor.trim(), positive.trim());
            offered += 1;
            if anchor == positive || [anchor, positive].iter().any(|text| text.chars().count() < SHORTEST) {
                refused += 1;
                continue;
            }
            let rank = rank(&[anchor, positive]);
            if rank < self.threshold.load(Relaxed) {
                kept.push(Pair { rank, anchor: anchor.to_string(), positive: positive.to_string() });
            }
        }
        self.offered.fetch_add(offered, Relaxed);
        self.refused.fetch_add(refused, Relaxed);
        let mut pairs = self.pairs.lock().unwrap();
        pairs.extend(kept);
        if pairs.len() > 2 * self.limit {
            keep_first(&mut pairs, self.limit);
            if let Some(last) = pairs.get(self.limit - 1) {
                self.threshold.store(last.rank, Relaxed);
            }
        }
    }

    pub fn finish(self) -> Vec<Pair> {
        let mut pairs = self.pairs.into_inner().unwrap();
        keep_first(&mut pairs, self.limit);
        pairs
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_draw_does_not_depend_on_the_order_and_holds_no_pair_twice() {
        let texts: Vec<(String, String)> =
            (0..100).map(|at| (format!("question number {at}"), format!("the answer to it, {at}"))).collect();
        let drawn = |order: &mut dyn Iterator<Item = usize>| {
            let draw = Draw::new(10);
            order.for_each(|at| draw.offer([(texts[at].0.as_str(), texts[at].1.as_str())].into_iter()));
            draw.finish().into_iter().map(|pair| pair.anchor).collect::<Vec<_>>()
        };
        let forward = drawn(&mut (0..100));
        assert_eq!(forward.len(), 10);
        assert_eq!(forward, drawn(&mut (0..100).rev().chain(0..100)));
    }

    #[test]
    fn a_text_paired_with_itself_is_refused() {
        let draw = Draw::new(10);
        draw.offer([("the same sentence", " the same sentence ")].into_iter());
        assert_eq!((draw.refused.load(Relaxed), draw.finish().len()), (1, 0));
    }
}
