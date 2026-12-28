//! Hacker News: its items, whose stories and comments also feed masked text training by their
//! `text`.
//!
//! The hub's `OpenPipe/hacker-news` ships `data/train-*.parquet` with the column `text`, the body
//! of a story or comment, beside `title`, `url`, `score` and the other fields of an item.
//!
//! The set pairs the title of each story with its body. A story without a text of its own is left
//! out, as are deleted and dead ones.
//!
//! File: scripts/datasets/hackernews.rs
//! Author: Ash Vardanian
//! Date: July 5, 2026

use std::path::Path;

use anyhow::{Context, Result};
use arrow::array::{Array, AsArray, BooleanArray};
use forkunion as fu;

use crate::library::downloads_and_row_readers::{Dataset, Draw, Reader, Set, Source, batches, glob_paths, strings};
use crate::library::text_columns_and_folding::html_to_text;
use crate::library::worker_pools_and_footprint::try_fold;

pub const DATASET: Dataset = Dataset {
    name: "hackernews",
    sources: &[Source::Hub { repository: "OpenPipe/hacker-news", revision: "main", patterns: &["*.parquet"] }],
    sets: &[Set {
        name: "hackernews",
        folder: "hackernews",
        reader: Reader::Pairs { columns: ["title", "body"], read },
    }],
};

fn read(download: &Path, draws: &mut [Draw], pool: &mut fu::ThreadPool) -> Result<()> {
    let files = glob_paths(download, "data/*.parquet")?;
    try_fold(pool, files.len(), draws, |draw, at| {
        for batch in batches(&files[at], &["type", "title", "text", "deleted", "dead"])? {
            let batch = batch?;
            let [kinds, titles, texts] = ["type", "title", "text"].map(|name| strings(&batch, name));
            let (kinds, titles, texts) = (kinds?, titles?, texts?);
            let flags = ["deleted", "dead"].map(|name| batch.column_by_name(name).context("no flag"));
            let [deleted, dead] = flags.map(|flag| flag.map(|column| column.as_boolean().clone()));
            let (deleted, dead) = (deleted?, dead?);
            let is_set = |flags: &BooleanArray, row| flags.is_valid(row) && flags.value(row);
            let posts = (0..batch.num_rows())
                .filter(|&row| kinds.is_valid(row) && kinds.value(row) == "story")
                .filter(|&row| titles.is_valid(row) && texts.is_valid(row))
                .filter(|&row| !is_set(&deleted, row) && !is_set(&dead, row))
                .map(|row| (html_to_text(titles.value(row), false), html_to_text(texts.value(row), false)));
            draw.offer(posts);
        }
        Ok(())
    })
}
