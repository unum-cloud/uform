//! AudioSet: 2 million labelled clips of sound, about 2.4 TB in all.
//!
//! The hub's `agkphysics/AudioSet` is Parquet with the columns `audio` and `human_labels`, read as
//! fetched: the loader joins the labels into a caption with commas as it trains. In the order of
//! their paths the files are `bal_train`, then `eval`, then `unbal_train`, so `--files N` takes the
//! curated 48 GB of `bal_train` and `eval` first.
//!
//! File: scripts/datasets/audioset.rs
//! Author: Ash Vardanian
//! Date: July 5, 2026

use crate::library::downloads_and_row_readers::{Dataset, Source};

pub const DATASET: Dataset = Dataset {
    name: "audioset",
    sources: &[Source::Hub { repository: "agkphysics/AudioSet", revision: "main", patterns: &["*.parquet"] }],
    sets: &[],
};
