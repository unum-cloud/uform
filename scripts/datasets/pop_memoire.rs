//! POP Mémoire: photographs of French heritage from the Ministry of Culture's open platform.
//!
//! The pictures lie in the platform's object store, and a table names the picture that each held
//! row shows, with its notice. No licence is written for the pictures themselves.
//! `addresses.parquet` in the download is that table. Every address is fetched whole and kept at up
//! to 2 megapixels.
//!
//! File: scripts/datasets/pop_memoire.rs
//! Author: Ash Vardanian
//! Date: December 31, 2026

use std::num::NonZeroUsize;

use crate::library::downloads_and_row_readers::{Dataset, Source, WantedDetail, list_address_table};

pub const DATASET: Dataset = Dataset {
    name: "pop-memoire",
    sources: &[Source::AddressList {
        list: list_address_table,
        detail: WantedDetail { pixels: 2_000_000, seconds: f64::INFINITY, bytes: 64 << 20 },
        connections_per_host: NonZeroUsize::new(8).unwrap(),
    }],
    sets: &[],
};
