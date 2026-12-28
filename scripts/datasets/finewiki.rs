//! FineWiki: Wikipedia in 325 languages, for masked text training.
//!
//! The hub's `HuggingFaceFW/finewiki` holds each language in `data/<code>wiki/*.parquet` with the
//! column `text`, so it is read as fetched.
//!
//! File: scripts/datasets/finewiki.rs
//! Author: Ash Vardanian
//! Date: July 5, 2026

use crate::library::downloads_and_row_readers::{Dataset, Source};

pub const DATASET: Dataset = Dataset {
    name: "finewiki",
    sources: &[Source::Hub { repository: "HuggingFaceFW/finewiki", revision: "main", patterns: &["*.parquet"] }],
    sets: &[],
};
