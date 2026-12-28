//! CodeSearchNet: the bodies of functions, for the share of code in masked text training.
//!
//! Every config of the hub's `code-search-net/code_search_net`, as `all/`, `python/` and `java/`,
//! is Parquet with the column `func_code_string`, so it is read as fetched. The masked text mixture
//! reads only `all/train-*.parquet`, and the configs of single languages come along.
//!
//! File: scripts/datasets/code_search_net.rs
//! Author: Ash Vardanian
//! Date: July 5, 2026

use crate::library::downloads_and_row_readers::{Dataset, Source};

pub const DATASET: Dataset = Dataset {
    name: "code-search-net",
    sources: &[Source::Hub {
        repository: "code-search-net/code_search_net",
        revision: "main",
        patterns: &["*.parquet"],
    }],
    sets: &[],
};
