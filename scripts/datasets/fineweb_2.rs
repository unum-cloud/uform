//! FineWeb-2: web text in many languages other than English, for masked text training.
//!
//! The hub's `HuggingFaceFW/fineweb-2` holds each language in `data/<code>/train/*.parquet` with
//! the column `text`, so it is read as fetched. `fetch_downloads_by_ranges hub` with `--patterns`
//! takes single languages, and `--files N` the first files of each.
//!
//! File: scripts/datasets/fineweb_2.rs
//! Author: Ash Vardanian
//! Date: July 5, 2026

use crate::library::downloads_and_row_readers::{Dataset, Source};

pub const DATASET: Dataset = Dataset {
    name: "fineweb-2",
    sources: &[Source::Hub { repository: "HuggingFaceFW/fineweb-2", revision: "main", patterns: &["*.parquet"] }],
    sets: &[],
};
