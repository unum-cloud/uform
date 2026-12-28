//! The Vault: functions in many programming languages, each with its docstring.
//!
//! The hub's `Fsoft-AIC/the-vault-function` holds `data/train/<tier>/<language>-*.parquet` on its
//! main branch, with the columns `docstring` and `code`, read as fetched. The branch that the hub
//! converted is corrupted, so the main one is taken.
//!
//! File: scripts/datasets/the_vault.rs
//! Author: Ash Vardanian
//! Date: July 5, 2026

use crate::library::downloads_and_row_readers::{Dataset, Source};

pub const DATASET: Dataset = Dataset {
    name: "the-vault",
    sources: &[Source::Hub { repository: "Fsoft-AIC/the-vault-function", revision: "main", patterns: &["*.parquet"] }],
    sets: &[],
};
