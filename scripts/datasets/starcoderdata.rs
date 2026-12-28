//! StarCoder data: BigCode's corpus of code in 86 languages, for masked text training.
//!
//! The hub's `bigcode/starcoderdata` holds each language in `<language>/train-*.parquet` with the
//! column `content`, so it is read as fetched. The repository is gated, so `HF_TOKEN` has to be
//! set.
//!
//! File: scripts/datasets/starcoderdata.rs
//! Author: Ash Vardanian
//! Date: July 5, 2026

use crate::library::downloads_and_row_readers::{Dataset, Source};

pub const DATASET: Dataset = Dataset {
    name: "starcoderdata",
    sources: &[Source::Hub { repository: "bigcode/starcoderdata", revision: "main", patterns: &["*.parquet"] }],
    sets: &[],
};
