//! XLCoST: descriptions in natural language with the programs they describe, across languages.
//!
//! The main branch of the hub's `codeparrot/xlcost-text-to-code` is a loading script that is
//! refused, so the Parquet that the hub converted is taken instead:
//! `<language>-program-level/train/*.parquet` with the columns `text`, the anchor, and `code`, the
//! positive. It is read as fetched.
//!
//! File: scripts/datasets/xlcost.rs
//! Author: Ash Vardanian
//! Date: July 5, 2026

use crate::library::downloads_and_row_readers::{Dataset, Source};

pub const DATASET: Dataset = Dataset {
    name: "xlcost",
    sources: &[Source::Hub {
        repository: "codeparrot/xlcost-text-to-code",
        revision: "refs/convert/parquet",
        patterns: &["*.parquet"],
    }],
    sets: &[],
};
