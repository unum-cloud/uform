//! OpenSurfaces: crops of surfaces in photographs of rooms, each under the licence of its
//! photograph.
//!
//! The crops lie in the publisher's bucket, and a table names the crop that each held row shows,
//! with its material and its licence. The rows the publisher flags as inappropriate are not in the
//! table. `addresses.parquet` in the download is that table. Every address is fetched whole and
//! kept at up to 2 megapixels.
//!
//! File: scripts/datasets/opensurfaces.rs
//! Author: Ash Vardanian
//! Date: December 31, 2026

use std::num::NonZeroUsize;

use crate::library::downloads_and_row_readers::{Dataset, Source, WantedDetail, list_address_table};

pub const DATASET: Dataset = Dataset {
    name: "opensurfaces",
    sources: &[Source::AddressList {
        list: list_address_table,
        detail: WantedDetail { pixels: 2_000_000, seconds: f64::INFINITY, bytes: 64 << 20 },
        connections_per_host: NonZeroUsize::new(8).unwrap(),
    }],
    sets: &[],
};
