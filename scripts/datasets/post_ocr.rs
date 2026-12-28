//! PleIAs' Post-OCR-Correction: texts as they were read by a machine, with their corrections.
//!
//! The hub's `PleIAs/Post-OCR-Correction` is flat Parquet with the columns `text` and
//! `corrected_text`, read as fetched.
//!
//! File: scripts/datasets/post_ocr.rs
//! Author: Ash Vardanian
//! Date: July 5, 2026

use crate::library::downloads_and_row_readers::{Dataset, Source};

pub const DATASET: Dataset = Dataset {
    name: "post-ocr",
    sources: &[Source::Hub { repository: "PleIAs/Post-OCR-Correction", revision: "main", patterns: &["*.parquet"] }],
    sets: &[],
};
