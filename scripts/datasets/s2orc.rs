//! S2ORC: abstracts of scientific papers, each with the abstract of a paper it cites.
//!
//! The hub's `sentence-transformers/s2orc` holds three configs. Only `abstract-citation-pair` is
//! fetched, whose `train-*.parquet` files, 185 when they were last counted, have the columns
//! `abstract` and `citation`; the later `title-abstract-pair` and `title-citation-pair` have no
//! `citation`.
//!
//! File: scripts/datasets/s2orc.rs
//! Author: Ash Vardanian
//! Date: July 5, 2026

use std::path::Path;

use anyhow::Result;
use forkunion as fu;

use crate::library::downloads_and_row_readers::{Dataset, Draw, Reader, Set, Source, offer_columns};

pub const DATASET: Dataset = Dataset {
    name: "s2orc",
    sources: &[Source::Hub {
        repository: "sentence-transformers/s2orc",
        revision: "main",
        patterns: &["abstract-citation-pair/*.parquet"],
    }],
    sets: &[Set { name: "s2orc", folder: "s2orc", reader: Reader::Pairs { columns: ["abstract", "citation"], read } }],
};

fn read(download: &Path, draws: &mut [Draw], pool: &mut fu::ThreadPool) -> Result<()> {
    offer_columns(download, "abstract-citation-pair/*.parquet", ["abstract", "citation"], draws, pool)
}
