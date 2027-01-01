//! Open Food Facts: photographs of packaged food by its volunteers, under CC BY-SA 3.0.
//!
//! The pictures lie in the project's public bucket, and a table names the picture that each held
//! row shows, with its product's code and names. The project's picture server is not asked.
//! `addresses.parquet` in the download is that table. Every address is fetched whole and kept at up
//! to 2 megapixels.
//!
//! File: scripts/datasets/openfoodfacts.rs
//! Author: Ash Vardanian
//! Date: December 31, 2026

use std::num::NonZeroUsize;

use crate::library::downloads_and_row_readers::{Dataset, Source, WantedDetail, list_address_table};

pub const DATASET: Dataset = Dataset {
    name: "openfoodfacts",
    sources: &[Source::AddressList {
        list: list_address_table,
        detail: WantedDetail { pixels: 2_000_000, seconds: f64::INFINITY, bytes: 64 << 20 },
        connections_per_host: NonZeroUsize::new(64).unwrap(),
    }],
    sets: &[],
};
