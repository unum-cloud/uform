//! RSICD: about 11 thousand pictures of the Earth from above, with five captions each.
//!
//! The hub's `arampacha/rsicd` already has the columns `image` and `captions` that a set of
//! pictures has, so it is read as fetched, all three of its splits: train, valid and test.
//!
//! File: scripts/datasets/rsicd.rs
//! Author: Ash Vardanian
//! Date: July 5, 2026

use crate::library::downloads_and_row_readers::{Dataset, Source};

pub const DATASET: Dataset = Dataset {
    name: "rsicd",
    sources: &[Source::Hub { repository: "arampacha/rsicd", revision: "main", patterns: &["*.parquet"] }],
    sets: &[],
};
