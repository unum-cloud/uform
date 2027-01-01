//! Fireviewer: pictures of fire and smoke, gathered from FASDD and Pyro-SDIS.
//!
//! FASDD gives its parts from drones and from satellites, and Pyro-SDIS the lookout cameras;
//! FASDD's part from ordinary cameras is left out. The hub's
//! `fireviewer/fire-smoke-detection-corpus-v1` ships `data/*/*.parquet` with each picture's bytes,
//! its source, its split, its licence and its boxes as JSON. A picture is licensed CC BY-SA 4.0 or
//! Apache 2.0, as its row says.
//!
//! A picture is labelled with the classes that its boxes mark, visible flame and visible smoke. The
//! source's own test split is kept from training.
//!
//! File: scripts/datasets/fireviewer.rs
//! Author: Ash Vardanian
//! Date: December 28, 2026

use std::collections::BTreeSet;
use std::fmt;
use std::fs::File;
use std::path::Path;

use anyhow::{Context, Result, bail};
use arrow::array::{Array, AsArray};
use forkunion as fu;
use parquet::arrow::ProjectionMask;
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;

use crate::library::downloads_and_row_readers::{
    Dataset, PictureMetadata, PictureWorker, Reader, Set, Source, glob_paths, strings,
};
use crate::library::worker_pools_and_footprint::try_fold;

pub const DATASET: Dataset = Dataset {
    name: "fireviewer",
    sources: &[Source::Hub {
        repository: "fireviewer/fire-smoke-detection-corpus-v1",
        revision: "97d7bfe3f47d0d31887a78d917664183cd2de8f3",
        patterns: &["*", "!*assets*"],
    }],
    sets: &[Set { name: "fireviewer", folder: "fireviewer", reader: Reader::Pictures { domain: "hazard", read } }],
};

/// The most pixels a picture is stored in.
const STORED_PIXELS: usize = 2_000_000;

/// The one of the known values that a source has here.
fn known<Value: Copy>(values: &[(&str, Value)], value: &str) -> Result<Value> {
    let found = values.iter().find(|(name, _)| *name == value);
    Ok(found.with_context(|| format!("{value} is not known"))?.1)
}

const FIREVIEWER_SPLITS: [(&str, &str); 3] = [("train", "train"), ("validation", "validation"), ("test", "test")];
const FIREVIEWER_LICENSES: [(&str, &str); 2] = [("CC-BY-SA-4.0", "CC-BY-SA-4.0"), ("Apache-2.0", "Apache-2.0")];
const FIREVIEWER_CLASSES: [(&str, (&str, &str)); 2] =
    [("flame_visible", ("flame_visible", "flame")), ("smoke_visible", ("smoke_visible", "smoke"))];
/// The collections that are not packed: FASDD's pictures from ordinary cameras carry the watermarks
/// of stock agencies, so their claim of CC BY-SA 4.0 is not credible.
const FIREVIEWER_LEFT_OUT: [&str; 1] = ["fasdd-cv"];

#[derive(serde::Deserialize)]
struct Mark<'a> {
    class_name: &'a str,
}

/// The classes that a row's boxes mark, read without a list of the boxes.
struct Labels(BTreeSet<(&'static str, &'static str)>);

impl<'de> serde::Deserialize<'de> for Labels {
    fn deserialize<Boxes: serde::Deserializer<'de>>(boxes: Boxes) -> Result<Self, Boxes::Error> {
        struct Visitor;
        impl<'de> serde::de::Visitor<'de> for Visitor {
            type Value = Labels;

            fn expecting(&self, out: &mut fmt::Formatter) -> fmt::Result {
                out.write_str("a list of boxes")
            }

            fn visit_seq<Marks: serde::de::SeqAccess<'de>>(self, mut marks: Marks) -> Result<Labels, Marks::Error> {
                let mut labels = BTreeSet::new();
                while let Some(mark) = marks.next_element::<Mark<'de>>()? {
                    labels.insert(known(&FIREVIEWER_CLASSES, mark.class_name).map_err(serde::de::Error::custom)?);
                }
                Ok(Labels(labels))
            }
        }
        boxes.deserialize_seq(Visitor)
    }
}

fn read(download: &Path, workers: &mut [PictureWorker], pool: &mut fu::ThreadPool) -> Result<()> {
    let files = glob_paths(download, "data/*/*.parquet")?;
    let mut groups = Vec::new();
    for path in &files {
        let groups_of_file = ParquetRecordBatchReaderBuilder::try_new(File::open(path)?)?.metadata().num_row_groups();
        groups.extend((0..groups_of_file).map(|group| (path, group)));
    }
    try_fold(pool, groups.len(), workers, |worker, at| {
        let (path, group) = groups[at];
        let builder = ParquetRecordBatchReaderBuilder::try_new(File::open(path)?)?;
        let names = ["image", "source_name", "source_record_id", "split", "license", "annotations_json"];
        let mask = ProjectionMask::columns(builder.parquet_schema(), names);
        for batch in builder.with_projection(mask).with_row_groups(vec![group]).with_batch_size(64).build()? {
            let batch = batch?;
            let images = batch["image"].as_struct().column_by_name("bytes").context("no bytes")?.as_binary::<i32>();
            let columns = ["source_name", "source_record_id", "split", "license", "annotations_json"];
            let [sources, records, splits, licenses, annotations] = columns.map(|name| strings(&batch, name));
            let (sources, records, splits) = (sources?, records?, splits?);
            let (licenses, annotations) = (licenses?, annotations?);
            for row in 0..batch.num_rows() {
                let collection = match (sources.value(row), records.value(row).split(':').next()) {
                    ("fasdd", Some("CV")) => "fasdd-cv",
                    ("fasdd", Some("UAV")) => "fasdd-uav",
                    ("fasdd", Some("RS")) => "fasdd-rs",
                    ("pyro-sdis", _) => "pyro-sdis",
                    other => bail!("no such collection as {other:?}"),
                };
                if FIREVIEWER_LEFT_OUT.contains(&collection) {
                    continue;
                }
                let Labels(labels) = serde_json::from_str(annotations.value(row))?;
                let facts = PictureMetadata {
                    split: known(&FIREVIEWER_SPLITS, splits.value(row))?,
                    collection: Some(collection),
                    license: known(&FIREVIEWER_LICENSES, licenses.value(row))?,
                    labels,
                    address: None,
                    caption: None,
                    published_sha256: None,
                };
                worker.offer(if images.is_valid(row) { images.value(row) } else { &[] }, STORED_PIXELS, facts)?;
            }
        }
        Ok(())
    })
}
