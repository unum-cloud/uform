//! POJ-104: programs in C++ that solve the same problems, from CodeXGLUE's detection of clones.
//!
//! The main branch of the hub's `google/code_x_glue_cc_clone_detection_poj104` is a loading script
//! that current versions of `datasets` refuse, so the Parquet that the hub converted is taken
//! instead: `default/train/*.parquet` with the columns `id`, `code` and `label`. A row pairs
//! `label` as the anchor with `code` as the positive, and is read as fetched.
//!
//! File: scripts/datasets/poj_104.rs
//! Author: Ash Vardanian
//! Date: July 5, 2026

use crate::library::downloads_and_row_readers::{Dataset, Source};

pub const DATASET: Dataset = Dataset {
    name: "poj-104",
    sources: &[Source::Hub {
        repository: "google/code_x_glue_cc_clone_detection_poj104",
        revision: "refs/convert/parquet",
        patterns: &["*.parquet"],
    }],
    sets: &[],
};
