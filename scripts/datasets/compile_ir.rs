//! ComPile: the textual intermediate representation of LLVM, about 2.7 TB in all.
//!
//! The hub's `llvm-ml/ComPile` is Parquet with the text in `content` and columns that say where
//! each row and its licence are from, so it is read as fetched. It is large enough that `--files N`
//! should bound what is taken.
//!
//! File: scripts/datasets/compile_ir.rs
//! Author: Ash Vardanian
//! Date: July 5, 2026

use crate::library::downloads_and_row_readers::{Dataset, Source};

pub const DATASET: Dataset = Dataset {
    name: "compile-ir",
    sources: &[Source::Hub { repository: "llvm-ml/ComPile", revision: "main", patterns: &["*.parquet"] }],
    sets: &[],
};
