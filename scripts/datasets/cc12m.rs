//! Conceptual 12M: 12.4 million pictures of the web with their alternative text, chosen by Google's
//! filters.
//!
//! The publisher does not serve its file of links, so the list is the hub's copy of it,
//! `google-research-datasets/conceptual_12m`, as the hub converted it to Parquet: an address and a
//! caption in each row. Every address is fetched whole and kept at up to 2 megapixels. The list is
//! free to use with attribution, and each picture stays under the terms of its own site.
//!
//! File: scripts/datasets/cc12m.rs
//! Author: Ash Vardanian
//! Date: December 31, 2026

use std::num::NonZeroUsize;
use std::path::Path;

use anyhow::Result;

use crate::library::downloads_and_row_readers::{
    AddressedFiles, Dataset, Source, WantedDetail, list_unnamed_addresses,
};

/// What is wanted of a picture: 2 megapixels, and no file above 64 MiB.
const DETAIL: WantedDetail = WantedDetail { pixels: 2_000_000, seconds: f64::INFINITY, bytes: 64 << 20 };

pub const DATASET: Dataset = Dataset {
    name: "cc12m",
    sources: &[
        Source::Hub {
            repository: "google-research-datasets/conceptual_12m",
            revision: "refs/convert/parquet",
            patterns: &["default/train/*.parquet"],
        },
        Source::AddressList {
            list: list_addressed_files,
            detail: DETAIL,
            connections_per_host: NonZeroUsize::new(16).unwrap(),
        },
    ],
    sets: &[],
};

fn list_addressed_files(download: &Path, files: &mut AddressedFiles) -> Result<()> {
    list_unnamed_addresses(download, "default/train/*.parquet", "image_url", files)
}
