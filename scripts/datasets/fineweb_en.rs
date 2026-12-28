//! FineWeb: English web text for masked training, of which the mixture reads the 100BT sample.
//!
//! The hub's `HuggingFaceFW/fineweb` is Parquet with the column `text`, both
//! `sample/100BT/*.parquet` and the dumps `data/CC-MAIN-*`, so it is read as fetched. The whole
//! repository is enormous, so `--files N` should bound what is taken: the first files stand in for
//! the 100BT sample, and the same number always takes the same ones.
//!
//! File: scripts/datasets/fineweb_en.rs
//! Author: Ash Vardanian
//! Date: July 5, 2026

use crate::library::downloads_and_row_readers::{Dataset, Source};

pub const DATASET: Dataset = Dataset {
    name: "fineweb-en",
    sources: &[Source::Hub { repository: "HuggingFaceFW/fineweb", revision: "main", patterns: &["*.parquet"] }],
    sets: &[],
};
