//! LAION-aesthetics: the part of reLAION-2B whose pictures score high for their looks.
//!
//! The hub's `laion/relaion2B-multi-aesthetic` holds the addresses of the pictures and what is
//! known of them, not the pictures, so what is fetched is an index in Parquet. The pictures behind
//! the addresses are not crawled yet.
//!
//! File: scripts/datasets/laion_aesthetics.rs
//! Author: Ash Vardanian
//! Date: July 5, 2026

use crate::library::downloads_and_row_readers::{Dataset, Source};

pub const DATASET: Dataset = Dataset {
    name: "laion-aesthetics",
    sources: &[Source::Hub {
        repository: "laion/relaion2B-multi-aesthetic",
        revision: "main",
        patterns: &["*.parquet"],
    }],
    sets: &[],
};
