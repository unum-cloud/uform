//! Rows of pairs and the Parquet shards that hold them.
//!
//! File: scripts/datasets/wikipedia_pairs_rows.rs
//! Author: Ash Vardanian
//! Date: December 27, 2026

use std::fs::{File, create_dir_all, rename};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use arrow::array::{ArrayRef, FixedSizeBinaryArray, ListBuilder, RecordBatch, StringArray, StringBuilder, UInt32Array};
use arrow::datatypes::{DataType, Field, Schema};
use corpus_tools::shards::writer;
use rayon::prelude::*;

use crate::Failure;

pub const SHARD_ROWS: usize = 100_000;
const GROUP_ROWS: usize = 4_000;

pub struct Row {
    pub query: String,
    pub passage: String,
    pub others: Vec<String>,
    /// Rows of one item mean the same, so training attracts them to each other.
    pub item: u128,
    /// Rows of one source are about one subject, and never repel each other.
    pub source: u128,
    pub document: u128,
    pub detail: u32,
}

/// One set's folder, and the names of the columns that differ between sets.
#[derive(Clone)]
pub struct Set {
    pub folder: PathBuf,
    pub others: Option<&'static str>,
    pub detail: &'static str,
}

#[derive(Clone, Copy, Default)]
pub struct Written {
    pub rows: usize,
    pub others: usize,
    pub shards: usize,
    pub bytes: u64,
}

impl std::ops::AddAssign for Written {
    fn add_assign(&mut self, more: Self) {
        self.rows += more.rows;
        self.others += more.others;
        self.shards += more.shards;
        self.bytes += more.bytes;
    }
}

/// What an article is about: its Wikidata item, under a key laid out like a document's, or itself
/// without one.
pub fn subject(document: u128, entity: u32) -> u128 {
    if entity == 0 { document } else { 0xFFFF << 112 | u128::from(entity) << 80 | 0x8000 << 64 | 0x8000 << 48 }
}

fn batch(set: &Set, rows: &[&Row]) -> Result<RecordBatch, Failure> {
    let text =
        |of: fn(&Row) -> &str| Arc::new(StringArray::from_iter_values(rows.iter().map(|row| of(row)))) as ArrayRef;
    let mut columns = vec![("query", text(|row| &row.query)), ("passage", text(|row| &row.passage))];
    if let Some(name) = set.others {
        let element = Field::new("element", DataType::Utf8, true);
        let mut lists = ListBuilder::new(StringBuilder::new()).with_field(element);
        for row in rows {
            row.others.iter().for_each(|other| lists.values().append_value(other));
            lists.append(true);
        }
        columns.push((name, Arc::new(lists.finish())));
    }
    let mut push = |name, of: fn(&Row) -> u128| {
        let keys = FixedSizeBinaryArray::try_from_iter(rows.iter().map(|row| of(row).to_be_bytes()));
        columns.push((name, Arc::new(keys.unwrap_or_else(|_| FixedSizeBinaryArray::new_null(16, 0)))));
    };
    push("item", |row| row.item);
    push("source", |row| row.source);
    push("document", |row| row.document);
    columns.push((set.detail, Arc::new(UInt32Array::from_iter_values(rows.iter().map(|row| row.detail)))));
    let field = |(name, column): &(&str, ArrayRef)| {
        Field::new(*name, column.data_type().clone(), !matches!(*name, "item" | "source"))
    };
    let fields: Vec<_> = columns.iter().map(field).collect();
    Ok(RecordBatch::try_new(Arc::new(Schema::new(fields)), columns.into_iter().map(|(_, column)| column).collect())?)
}

/// Writes one shard, `<subset>-<number>.parquet`, whole or not at all.
pub fn write(set: &Set, subset: &str, shard: usize, rows: &[&Row]) -> Result<Written, Failure> {
    let path = set.folder.join(format!("{subset}-{shard:05}.parquet"));
    create_dir_all(&set.folder)?;
    let partial = path.with_extension("partial");
    let mut writer = writer(File::create(&partial)?, batch(set, &[])?.schema(), GROUP_ROWS)?;
    for group in rows.chunks(GROUP_ROWS) {
        writer.write(&batch(set, group)?)?;
    }
    writer.close()?;
    rename(&partial, &path)?;
    let others = rows.iter().filter(|row| !row.others.is_empty()).count();
    Ok(Written { rows: rows.len(), others, shards: 1, bytes: Path::new(&path).metadata()?.len() })
}

/// Writes shards of rows that are made on demand, a few shards at a time.
pub fn write_all<Item: Sync>(
    set: &Set,
    subset: &str,
    items: &[Item],
    row: impl Fn(&Item) -> Row + Sync,
) -> Result<Written, Failure> {
    let mut written = Written::default();
    for (batch, shards) in items.chunks(16 * SHARD_ROWS).enumerate() {
        let one = |(shard, items): (usize, &[Item])| {
            let rows: Vec<_> = items.iter().map(&row).collect();
            write(set, subset, 16 * batch + shard, &rows.iter().collect::<Vec<_>>())
        };
        for shard in shards.par_chunks(SHARD_ROWS).enumerate().map(one).collect::<Vec<_>>() {
            written += shard?;
        }
    }
    Ok(written)
}
