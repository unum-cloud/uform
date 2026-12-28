//! WebVid-10M: about 10 million short films, each with a text.
//!
//! The hub's `jxie/webvid_10m` holds the films inside its Parquet files, so it is read as fetched.
//!
//! File: scripts/datasets/webvid_10m.rs
//! Author: Ash Vardanian
//! Date: July 5, 2026

use crate::library::downloads_and_row_readers::{Dataset, Source};

pub const DATASET: Dataset = Dataset {
    name: "webvid-10m",
    sources: &[Source::Hub { repository: "jxie/webvid_10m", revision: "main", patterns: &["*.parquet"] }],
    sets: &[],
};
