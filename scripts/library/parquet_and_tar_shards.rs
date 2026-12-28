//! The shards of a scan by their dataset, reads that outlive a failure of a mounted bucket, and new
//! shards in the corpus' encoding.
//!
//! File: scripts/library/parquet_and_tar_shards.rs
//! Author: Ash Vardanian
//! Date: December 27, 2026

use std::collections::{BTreeMap, BTreeSet};
use std::fs::{self, File};
use std::path::{Path, PathBuf};
use std::time::Duration;

use anyhow::{Context, Result, ensure};
use arrow::datatypes::SchemaRef;
use parquet::arrow::ArrowWriter;
use parquet::basic::{Compression, ZstdLevel};
use parquet::file::properties::{EnabledStatistics, WriterProperties};

const ATTEMPTS: u64 = 5;

pub fn find_shards(root: &Path, patterns: &[String]) -> Result<Vec<PathBuf>> {
    let mut paths = BTreeSet::new();
    for pattern in patterns {
        let pattern = root.join(pattern);
        let before = paths.len();
        for path in glob::glob(pattern.to_str().context("the glob is not UTF-8")?)? {
            paths.insert(path?);
        }
        ensure!(paths.len() > before, "no new shards match {}", pattern.display());
    }
    Ok(paths.into_iter().collect())
}

/// The shards by dataset, which is the first folder under the root, without the datasets that
/// `output` has a list of. Datasets of fewer shards come first, so that their lists are not kept
/// waiting.
pub fn unchecked_datasets(root: &Path, patterns: &[String], output: &Path) -> Result<Vec<(String, Vec<PathBuf>)>> {
    let mut datasets = BTreeMap::<String, Vec<PathBuf>>::new();
    for path in find_shards(root, patterns)? {
        let dataset = path.strip_prefix(root)?.iter().next().and_then(|name| name.to_str());
        datasets.entry(dataset.context("the dataset has no name")?.to_string()).or_default().push(path);
    }
    datasets.retain(|dataset, _| !list_path(output, dataset).exists());
    fs::create_dir_all(output)?;
    let mut datasets: Vec<_> = datasets.into_iter().collect();
    datasets.sort_by_key(|(_, paths)| paths.len());
    Ok(datasets)
}

pub fn list_path(output: &Path, dataset: &str) -> PathBuf {
    output.join(format!("{dataset}.tsv"))
}

/// Runs `read` until it works, for up to seven minutes: a mount may show a replaced object as it
/// was for five.
pub fn retry<T>(path: &Path, mut read: impl FnMut() -> Result<T>) -> Result<T> {
    for attempt in 1..ATTEMPTS {
        match read() {
            Ok(value) => return Ok(value),
            Err(error) => println!("attempt {attempt} on {}: {error:#}", path.display()),
        }
        std::thread::sleep(Duration::from_secs(40 * attempt));
    }
    read().with_context(|| path.display().to_string())
}

/// Makes `<output>/<set>/<release>/train`.
pub fn train_folder(output: &Path, set: &str, release: &str) -> Result<PathBuf> {
    let folder = output.join(set).join(release).join("train");
    fs::create_dir_all(&folder)?;
    Ok(folder)
}

pub fn writer(file: File, schema: SchemaRef, rows_in_group: usize) -> Result<ArrowWriter<File>> {
    let properties = WriterProperties::builder()
        .set_compression(Compression::ZSTD(ZstdLevel::try_new(3)?))
        .set_max_row_group_row_count(Some(rows_in_group))
        .set_statistics_enabled(EnabledStatistics::Chunk)
        .set_offset_index_disabled(true)
        .build();
    Ok(ArrowWriter::try_new(file, schema, Some(properties))?)
}

pub fn peak_memory() -> Result<String> {
    let status = std::fs::read_to_string("/proc/self/status")?;
    let peak = status.lines().find_map(|line| line.strip_prefix("VmHWM:")).context("no VmHWM")?;
    Ok(peak.trim().to_string())
}
