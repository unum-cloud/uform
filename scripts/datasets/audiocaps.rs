//! AudioCaps: 50 thousand clips of sound, each with a caption.
//!
//! The hub's `OpenSound/audiocaps` is Parquet that already has the columns `caption` and `audio`,
//! so it is read as fetched.
//!
//! File: scripts/datasets/audiocaps.rs
//! Author: Ash Vardanian
//! Date: July 5, 2026

use crate::library::downloads_and_row_readers::{Dataset, Source};

pub const DATASET: Dataset = Dataset {
    name: "audiocaps",
    sources: &[Source::Hub { repository: "OpenSound/audiocaps", revision: "main", patterns: &["*.parquet"] }],
    sets: &[],
};
