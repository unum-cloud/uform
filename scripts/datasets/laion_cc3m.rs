//! Conceptual Captions: 3.3 million pictures of the web with their alternative text, cleaned by
//! rules.
//!
//! The bucket calls the set `laion-cc3m` after the copy it first took. The list is the hub's
//! `google-research-datasets/conceptual_captions`, whose `unlabeled` part holds an address and a
//! caption in each training row. Every address is fetched whole and kept at up to 2 megapixels. The
//! list is free to use with attribution, and each picture stays under the terms of its own site.
//!
//! File: scripts/datasets/laion_cc3m.rs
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
    name: "laion-cc3m",
    sources: &[
        Source::Hub {
            repository: "google-research-datasets/conceptual_captions",
            revision: "0bb028f274446e0b102c1253d087a98eeb4519a3",
            patterns: &["unlabeled/train-*.parquet"],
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
    list_unnamed_addresses(download, "unlabeled/train-*.parquet", "image_url", files)
}
