//! Seraphim: pictures of drones that others filmed, gathered from 23 sets.
//!
//! The hub's `lgrzybowski/seraphim-drone-detection-dataset` ships each split as zip archives of
//! pictures, `<split>/images/*.zip`, beside the boxes of all of them in
//! `<split>/labels/batch_001.zip`. It does not say which of the 23 sets a picture is from. It is
//! licensed CC BY 4.0.
//!
//! A picture with a box is labelled `drone`, and one without has no label. The source's own test
//! split is kept from training.
//!
//! File: scripts/datasets/seraphim_drones.rs
//! Author: Ash Vardanian
//! Date: December 28, 2026

use std::collections::HashMap;
use std::fs::File;
use std::io::{BufReader, Read};
use std::path::Path;

use anyhow::{Context, Result, ensure};
use forkunion as fu;
use stringzilla as sz;

use crate::library::downloads_and_row_readers::{
    Dataset, PictureMetadata, PictureWorker, Reader, Set, Source, glob_paths,
};
use crate::library::worker_pools_and_footprint::try_fold;

pub const DATASET: Dataset = Dataset {
    name: "seraphim-drones",
    sources: &[Source::Hub {
        repository: "lgrzybowski/seraphim-drone-detection-dataset",
        revision: "5b1c8348bf67e6836e3dbc42b053a5a4bfdec925",
        patterns: &["*", "!*assets*"],
    }],
    sets: &[Set {
        name: "seraphim-drones",
        folder: "seraphim-drones",
        reader: Reader::Pictures { domain: "aerial", read },
    }],
};

fn open(path: &Path) -> Result<zip::ZipArchive<BufReader<File>>> {
    Ok(zip::ZipArchive::new(BufReader::new(File::open(path)?))?)
}

/// Visits the files of an archive by their names without the ending, each worker reading through
/// an archive of its own.
fn for_each_file<Worker: Send>(
    path: &Path,
    workers: &mut [Worker],
    pool: &mut fu::ThreadPool,
    visit: impl Fn(&mut Worker, &str, &[u8]) -> Result<()> + Sync,
) -> Result<()> {
    let count = open(path)?.len();
    let mut readers: Vec<_> = workers.iter_mut().map(|worker| (None, Vec::new(), worker)).collect();
    try_fold(pool, count, &mut readers, |(archive, file, worker), at| {
        let archive = match archive {
            Some(archive) => archive,
            closed => closed.insert(open(path)?),
        };
        let mut entry = archive.by_index(at)?;
        if entry.is_dir() {
            return Ok(());
        }
        file.clear();
        entry.read_to_end(file)?;
        let name = Path::new(entry.name()).file_stem().and_then(|name| name.to_str());
        visit(worker, name.context("a file has no name")?, file)
    })
}

fn read(download: &Path, workers: &mut [PictureWorker], pool: &mut fu::ThreadPool) -> Result<()> {
    for split in ["train", "test"] {
        let mut found: Vec<Vec<(u64, String, bool)>> = (0..pool.threads_count()).map(|_| Vec::new()).collect();
        for_each_file(&download.join(split).join("labels/batch_001.zip"), &mut found, pool, |found, name, boxes| {
            found.push((sz::hash(name, 0), name.to_string(), !boxes.trim_ascii().is_empty()));
            Ok(())
        })?;
        let mut marked = HashMap::new();
        for (hash, name, is_marked) in found.into_iter().flatten() {
            ensure!(marked.insert(hash, is_marked).is_none(), "the labels of {name} share their hash with others");
        }
        for path in glob_paths(&download.join(split), "images/*.zip")? {
            for_each_file(&path, workers, pool, |worker, name, file| {
                let is_marked = marked.get(&sz::hash(name, 0)).with_context(|| format!("no labels of {name}"))?;
                let labels = is_marked.then_some(("drone", "drone")).into_iter().collect();
                let facts = PictureMetadata {
                    split,
                    collection: None,
                    license: "CC-BY-4.0",
                    labels,
                    address: None,
                    caption: None,
                    published_sha256: None,
                };
                worker.offer(file, 2_000_000, facts)
            })?;
        }
    }
    Ok(())
}
