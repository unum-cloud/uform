//! Finds the training rows whose picture is also in a test split of their own set, by the key both
//! have.
//!
//! File: scripts/tools/key_check.rs
//! Author: Ash Vardanian
//! Date: December 27, 2026

#[allow(dead_code)]
use std::collections::{BTreeMap, HashMap};
use std::fs::{self, File};
use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::{Context, Result};
use arrow::array::AsArray;
use clap::Parser;
use corpus_tools::{rows, shards};
use parquet::arrow::ProjectionMask;
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
use rayon::prelude::*;

#[derive(Parser)]
#[command(about = "Finds the training rows whose picture is also in a test split of their own set")]
struct Arguments {
    /// Glob of training shards under the root, all of one dataset
    train: String,
    /// Globs of the test shards
    #[arg(required = true)]
    tests: Vec<String>,
    #[arg(long)]
    root: PathBuf,
    /// Folder for `<dataset>.tsv`, the rows to cut
    #[arg(long)]
    output: PathBuf,
}

/// The key of every row; a key is a hash of the picture's file.
fn read_keys(path: &Path) -> Result<Vec<String>> {
    let builder = ParquetRecordBatchReaderBuilder::try_new(File::open(path)?)?;
    let mask = ProjectionMask::columns(builder.parquet_schema(), ["key"]);
    let mut keys = Vec::new();
    for batch in builder.with_projection(mask).build()? {
        for key in batch?.column(0).as_string::<i32>() {
            keys.push(key.context("a row has no key")?.to_string());
        }
    }
    Ok(keys)
}

fn main() -> Result<()> {
    let arguments = Arguments::parse();
    let start = Instant::now();
    let read = |patterns: &[String]| -> Result<Vec<(PathBuf, Vec<String>)>> {
        let paths = shards::find_shards(&arguments.root, patterns)?;
        paths
            .into_par_iter()
            .map(|path| {
                let keys = shards::retry(&path, || read_keys(&path))?;
                Ok((path, keys))
            })
            .collect()
    };
    let tests = read(&arguments.tests)?;
    let mut places = HashMap::<&str, (&str, usize)>::new();
    for (path, keys) in &tests {
        let shard = path.file_stem().and_then(|name| name.to_str()).context("no shard name")?;
        for (row, key) in keys.iter().enumerate() {
            places.entry(key).or_insert((shard, row));
        }
    }
    let train = read(std::slice::from_ref(&arguments.train))?;
    let dataset = arguments.train.split('/').next().context("no dataset")?;
    let lines = train.par_iter().map(|(path, keys)| {
        let found: BTreeMap<usize, _> =
            keys.iter().enumerate().filter_map(|(row, key)| Some((row, places.get(key.as_str())?))).collect();
        let names = shards::retry(path, || rows::name_rows(path, &found.keys().copied().collect::<Vec<_>>()))?;
        let shard = path.strip_prefix(&arguments.root)?.to_str().context("the path is not UTF-8")?;
        let mut lines = String::new();
        for (row, (test_shard, test_row)) in &found {
            let (name, test) = (&names[row], format!("{dataset} {test_shard} row {test_row}"));
            let fields = [dataset, shard, &name.key, &name.fingerprint, "picture", &test, "1.00", &row.to_string()];
            rows::write_line(&fields, &mut lines);
        }
        Ok((found.len(), lines))
    });
    let lines = lines.collect::<Result<Vec<_>>>()?;
    let table: String = std::iter::once("dataset\tshard\tkey\trow_sha256\trole\ttest\tshare\trow\n")
        .chain(lines.iter().map(|(_, lines)| lines.as_str()))
        .collect();
    fs::create_dir_all(&arguments.output)?;
    fs::write(shards::list_path(&arguments.output, dataset), &table)?;
    println!(
        "{dataset}: {} test rows hold {} pictures; {} of {} training rows show one of them; {} bytes written, {:.0} s, \
         peak memory {}",
        tests.iter().map(|(_, keys)| keys.len()).sum::<usize>(),
        places.len(),
        lines.iter().map(|(count, _)| count).sum::<usize>(),
        train.iter().map(|(_, keys)| keys.len()).sum::<usize>(),
        table.len(),
        start.elapsed().as_secs_f64(),
        shards::peak_memory()?
    );
    Ok(())
}
