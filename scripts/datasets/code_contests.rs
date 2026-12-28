//! DeepMind's CodeContests: problems of programming competitions with their solutions.
//!
//! The hub's `deepmind/code_contests` is Parquet on its main branch, read as fetched.
//!
//! File: scripts/datasets/code_contests.rs
//! Author: Ash Vardanian
//! Date: July 5, 2026

use crate::library::downloads_and_row_readers::{Dataset, Source};

pub const DATASET: Dataset = Dataset {
    name: "code-contests",
    sources: &[Source::Hub { repository: "deepmind/code_contests", revision: "main", patterns: &["*.parquet"] }],
    sets: &[],
};
