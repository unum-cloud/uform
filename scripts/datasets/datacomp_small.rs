//! DataComp-small: 12.8 million pictures of the web with their alternative text, chosen by CLIP
//! scores from a crawl of 2022 and 2023.
//!
//! The hub's `mlfoundations/datacomp_small` ships the index alone: a `uid`, the address, the text,
//! the width and height of the picture and the SHA-256 of its file. Every address is fetched whole
//! and kept at up to 2 megapixels; about half of them still answer. A picture of another shape than
//! the index names is a placeholder of its host and is left out. The text is kept as the picture's
//! English caption, with HTML character references read, though some are in other languages. The
//! index is licensed CC BY 4.0, and each picture stays under the terms of its own site.
//!
//! File: scripts/datasets/datacomp_small.rs
//! Author: Ash Vardanian
//! Date: December 30, 2026

use std::collections::{BTreeSet, HashMap, HashSet};
use std::num::NonZeroUsize;
use std::ops::Range;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use arrow::array::{Array, AsArray};
use arrow::compute::cast;
use arrow::datatypes::{DataType, Int64Type};
use forkunion as fu;

use crate::library::bucket_or_folder_store;
use crate::library::downloads_and_row_readers::{
    AddressedFiles, Dataset, PictureMetadata, PictureWorker, Reader, Set, Source, WantedDetail, batches, glob_paths,
    strings,
};
use crate::library::row_keys_and_fingerprints::read_hex;
use crate::library::text_columns_and_folding::decode_nested_html_entities;
use crate::library::worker_pools_and_footprint::try_fold;

/// What is wanted of a picture: 2 megapixels, and no file above 64 MiB.
const DETAIL: WantedDetail = WantedDetail { pixels: 2_000_000, seconds: f64::INFINITY, bytes: 64 << 20 };

pub const DATASET: Dataset = Dataset {
    name: "datacomp-small",
    sources: &[
        Source::Hub {
            repository: "mlfoundations/datacomp_small",
            revision: "b7dd54c19199236fe33f367ce7f88f412244fab8",
            patterns: &["*.parquet"],
        },
        Source::AddressList {
            list: list_addressed_files,
            detail: DETAIL,
            connections_per_host: NonZeroUsize::new(16).unwrap(),
        },
    ],
    sets: &[Set {
        name: "datacomp-small",
        folder: "datacomp-small",
        reader: Reader::Pictures { domain: "general", read: read_pictures },
    }],
};

/// Every address of the index, named by the index's `uid`.
fn list_addressed_files(download: &Path, files: &mut AddressedFiles) -> Result<()> {
    for path in glob_paths(download, "*.parquet")? {
        for batch in batches(&path, &["uid", "url"])? {
            let batch = batch?;
            let (names, addresses) = (strings(&batch, "uid")?, strings(&batch, "url")?);
            let named = names.iter().zip(addresses.iter()).filter_map(|(name, address)| name.zip(address));
            named.for_each(|(name, address)| files.push(address, name));
        }
    }
    Ok(())
}

/// The index's `uid` as the number its 32 hexadecimal digits spell.
fn uid_of(name: &str) -> Result<u128> {
    u128::from_str_radix(name, 16).with_context(|| format!("{name:?} is no uid of the index"))
}

/// What the index says of a picture.
struct IndexRow {
    /// Where its text lies in the texts of the rows.
    text: Range<usize>,
    shape: [usize; 2],
    sha256: Option<[u8; 32]>,
}

/// The rows of the index that were fetched, by `uid`, with their texts in one arena.
#[derive(Default)]
struct IndexRows {
    texts: String,
    rows: HashMap<u128, IndexRow>,
}

impl IndexRows {
    fn read(download: &Path, fetched: &HashSet<u128>) -> Result<Self> {
        let mut index = Self::default();
        let columns = ["uid", "text", "original_width", "original_height", "sha256"];
        for path in glob_paths(download, "*.parquet")? {
            for batch in batches(&path, &columns)? {
                let batch = batch?;
                let [uids, texts, digests] = ["uid", "text", "sha256"].map(|name| strings(&batch, name));
                let (uids, texts, digests) = (uids?, texts?, digests?);
                let side = |name: &str| cast(&batch[name], &DataType::Int64);
                let (widths, heights) = (side("original_width")?, side("original_height")?);
                let (widths, heights) = (widths.as_primitive::<Int64Type>(), heights.as_primitive::<Int64Type>());
                for row in (0..batch.num_rows()).filter(|&row| uids.is_valid(row) && texts.is_valid(row)) {
                    let uid = uid_of(uids.value(row))?;
                    if !fetched.contains(&uid) {
                        continue;
                    }
                    let start = index.texts.len();
                    index.texts.push_str(texts.value(row));
                    let shape = [usize::try_from(widths.value(row))?, usize::try_from(heights.value(row))?];
                    let sha256 = digests.is_valid(row).then(|| read_hex(digests.value(row)).ok()).flatten();
                    index.rows.insert(uid, IndexRow { text: start..index.texts.len(), shape, sha256 });
                }
            }
        }
        Ok(index)
    }
}

/// The columns of a fetched table that a picture is read by.
const FETCHED_COLUMNS: [&str; 5] = ["name", "address", "media", "tar_byte_offset", "tar_byte_length"];

/// Offers every fetched picture whose shape is still the index's, with its address and its text.
fn read_pictures(download: &Path, workers: &mut [PictureWorker], pool: &mut fu::ThreadPool) -> Result<()> {
    // A table whose cycle was packed and purged has no archive left, and is skipped.
    let has_its_archive = |table: &PathBuf| table.with_extension("tar").exists();
    let tables: Vec<PathBuf> =
        glob_paths(&download.join("fetched"), "fetched-*.parquet")?.into_iter().filter(has_its_archive).collect();
    let mut fetched = HashSet::new();
    for table in &tables {
        for batch in batches(table, &["name", "media"])? {
            let batch = batch?;
            let (names, media) = (strings(&batch, "name")?, strings(&batch, "media")?);
            for row in (0..batch.num_rows()).filter(|&row| media.is_valid(row) && media.value(row) == "picture") {
                fetched.insert(uid_of(names.value(row))?);
            }
        }
    }
    let index = IndexRows::read(download, &fetched)?;
    try_fold(pool, tables.len(), workers, |worker, at| {
        let archive = bucket_or_folder_store::map(&tables[at].with_extension("tar"))?;
        for batch in batches(&tables[at], &FETCHED_COLUMNS)? {
            let batch = batch?;
            let [names, addresses, media] = ["name", "address", "media"].map(|name| strings(&batch, name));
            let (names, addresses, media) = (names?, addresses?, media?);
            let offsets = batch["tar_byte_offset"].as_primitive::<Int64Type>();
            let lengths = batch["tar_byte_length"].as_primitive::<Int64Type>();
            for row in (0..batch.num_rows()).filter(|&row| media.is_valid(row) && media.value(row) == "picture") {
                let found = index.rows.get(&uid_of(names.value(row))?);
                let found = found.with_context(|| format!("the index does not name {}", names.value(row)))?;
                let text = &index.texts[found.text.clone()];
                let caption = match decode_nested_html_entities(text) {
                    Some(read) => worker.add_text(&read),
                    None => worker.add_text(text),
                };
                let metadata = PictureMetadata {
                    split: "train",
                    collection: None,
                    license: "research",
                    labels: BTreeSet::new(),
                    address: Some(worker.add_text(addresses.value(row))),
                    caption: Some(caption),
                    published_sha256: found.sha256,
                };
                let start = usize::try_from(offsets.value(row))?;
                let file = archive.get(start..start + usize::try_from(lengths.value(row))?);
                let file = file.with_context(|| format!("{} ends before its member", tables[at].display()))?;
                worker.offer_of_shape(file, found.shape, DETAIL.pixels, metadata)?;
            }
        }
        Ok(())
    })
}
