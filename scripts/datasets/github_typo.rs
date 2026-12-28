//! GitHub Typo Corpus: edits in which people corrected a typo on GitHub.
//!
//! The bucket that its authors published it in is closed. The hub's
//! `chirunder/github_typo_corrections` is a copy in flat Parquet with the edits taken out of it,
//! whose `text` is the anchor and `correction` the positive.
//!
//! File: scripts/datasets/github_typo.rs
//! Author: Ash Vardanian
//! Date: July 5, 2026

use std::path::Path;

use anyhow::Result;
use forkunion as fu;

use crate::library::downloads_and_row_readers::{Dataset, Draw, Reader, Set, Source, offer_columns};

pub const DATASET: Dataset = Dataset {
    name: "github-typo",
    sources: &[Source::Hub {
        repository: "chirunder/github_typo_corrections",
        revision: "main",
        patterns: &["*.parquet"],
    }],
    sets: &[Set {
        name: "github-typo",
        folder: "github-typo",
        reader: Reader::Pairs { columns: ["text", "correction"], read },
    }],
};

fn read(download: &Path, draws: &mut [Draw], pool: &mut fu::ThreadPool) -> Result<()> {
    offer_columns(download, "data/*.parquet", ["text", "correction"], draws, pool)
}
