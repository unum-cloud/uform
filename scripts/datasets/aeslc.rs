//! AESLC, the Annotated Enron Subject Line Corpus: pairs of an e-mail's body and its subject line.
//!
//! The hub's `aeslc` is flat Parquet, `data/train-*.parquet`, with the columns `email_body` and
//! `subject_line`, so it is read as fetched.
//!
//! File: scripts/datasets/aeslc.rs
//! Author: Ash Vardanian
//! Date: July 5, 2026

use crate::library::downloads_and_row_readers::{Dataset, Source};

pub const DATASET: Dataset = Dataset {
    name: "aeslc",
    sources: &[Source::Hub { repository: "aeslc", revision: "main", patterns: &["*.parquet"] }],
    sets: &[],
};
