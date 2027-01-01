//! iNaturalist: photographs of animals and plants by their observers, each under the licence that
//! its observer chose.
//!
//! The pictures lie in iNaturalist's open bucket, one original a photograph, and a table names the
//! photograph that each held row shows, with its observer, its species and its licence.
//! `addresses.parquet` in the download is that table. Every address is fetched whole and kept at up
//! to 2 megapixels.
//!
//! File: scripts/datasets/inaturalist.rs
//! Author: Ash Vardanian
//! Date: December 31, 2026

use std::num::NonZeroUsize;

use crate::library::downloads_and_row_readers::{Dataset, Source, WantedDetail, list_address_table};

pub const DATASET: Dataset = Dataset {
    name: "inaturalist",
    sources: &[Source::AddressList {
        list: list_address_table,
        detail: WantedDetail { pixels: 2_000_000, seconds: f64::INFINITY, bytes: 64 << 20 },
        connections_per_host: NonZeroUsize::new(64).unwrap(),
    }],
    sets: &[],
};
