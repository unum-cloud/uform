//! Shapes downloaded text pairs into training shards.
//!
//! File: scripts/tools/pack_downloads_into_shards.rs
//! Author: Ash Vardanian
//! Date: December 27, 2026

mod pair_sets_draw;
mod pair_sets_msmarco;
mod pair_sets_sources;
mod pair_sets_webfaq;

use std::fs::File;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::Ordering::Relaxed;
use std::time::Instant;

use anyhow::{Context, Result, bail};
use arrow::array::{ArrayRef, RecordBatch, StringArray};
use clap::Parser;
use corpus_tools::shards;
use rayon::prelude::*;

use crate::pair_sets_draw::{Draw, Pair};

const PAIRS_IN_SHARD: usize = 250_000;
/// The rows in a group of a set without lists of passages.
const ROWS_IN_GROUP: usize = 4_000;

#[derive(Parser)]
#[command(about = "Shapes downloaded text pairs into training shards")]
struct Arguments {
    /// The sets to build, each into `<output>/<set>/<release>/train`
    #[arg(required = true)]
    sets: Vec<String>,
    /// Folder of the downloaded sources, each named `<owner>--<name>`
    #[arg(long)]
    sources: PathBuf,
    /// Folder of WebFAQ's first two releases, for its three sets
    #[arg(long)]
    webfaq: Option<PathBuf>,
    #[arg(long)]
    output: PathBuf,
    /// At most this many pairs are drawn
    #[arg(long, default_value_t = 2_000_000)]
    limit: usize,
}

type Source = fn(&Draw, &Path) -> Result<()>;

fn build_drawn(arguments: &Arguments, set: &str) -> Result<(usize, usize)> {
    let (offer, columns): (Source, _) = match set {
        "stackexchange" => (pair_sets_sources::stackexchange, ["title", "body"]),
        "hackernews" => (pair_sets_sources::hackernews, ["title", "body"]),
        "s2orc" => (pair_sets_sources::s2orc, ["abstract", "citation"]),
        "c4-200m" => (pair_sets_sources::c4, ["corrupted", "corrected"]),
        "google-text-norm" => (pair_sets_sources::google_text_norm, ["written", "spoken"]),
        "github-typo" => (pair_sets_sources::github_typo, ["text", "correction"]),
        _ => bail!("no such set"),
    };
    let draw = Draw::new(arguments.limit);
    offer(&draw, &arguments.sources)?;
    let (offered, refused) = (draw.offered.load(Relaxed), draw.refused.load(Relaxed));
    println!("{set}: {refused} of {offered} pairs are too short or hold one text twice");
    let pairs = draw.finish();
    write_pairs(&arguments.output, set, columns, &pairs)?;
    Ok((offered, pairs.len()))
}

fn write_pairs(output: &Path, set: &str, [anchor, positive]: [&str; 2], pairs: &[Pair]) -> Result<()> {
    let folder = shards::train_folder(output, set, "v1")?;
    pairs.par_chunks(PAIRS_IN_SHARD).enumerate().try_for_each(|(shard, pairs)| {
        let column =
            |text: fn(&Pair) -> &str| Arc::new(StringArray::from_iter_values(pairs.iter().map(text))) as ArrayRef;
        let columns = [(anchor, column(|pair| &pair.anchor), true), (positive, column(|pair| &pair.positive), true)];
        let batch = RecordBatch::try_from_iter_with_nullable(columns)?;
        let file = File::create_new(folder.join(format!("all-{shard:05}.parquet")))?;
        let mut writer = shards::writer(file, batch.schema(), ROWS_IN_GROUP)?;
        writer.write(&batch)?;
        writer.close()?;
        Ok(())
    })
}

fn bytes_under(folder: &Path) -> Result<u64> {
    let mut bytes = 0;
    for entry in std::fs::read_dir(folder)? {
        let entry = entry?;
        bytes += if entry.file_type()?.is_dir() { bytes_under(&entry.path())? } else { entry.metadata()?.len() };
    }
    Ok(bytes)
}

fn main() -> Result<()> {
    let arguments = Arguments::parse();
    let webfaq = || arguments.webfaq.as_deref().context("the set is read from --webfaq");
    for set in &arguments.sets {
        let start = Instant::now();
        let (read, written) = match set.as_str() {
            "msmarco" => pair_sets_msmarco::build(&arguments.sources, &arguments.output),
            "webfaq" => pair_sets_webfaq::pairs(webfaq()?, &arguments.output),
            "webfaq-aligned" => pair_sets_webfaq::aligned(webfaq()?, &arguments.output),
            "webfaq-negatives" => pair_sets_webfaq::with_negatives(webfaq()?, &arguments.output),
            set => build_drawn(&arguments, set),
        }
        .with_context(|| set.clone())?;
        println!(
            "{set}: {read} rows read, {written} written, {} bytes, {:.0} s, peak memory {}",
            bytes_under(&arguments.output.join(set))?,
            start.elapsed().as_secs_f64(),
            shards::peak_memory()?
        );
    }
    Ok(())
}
