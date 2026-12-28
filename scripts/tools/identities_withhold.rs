//! Writes a shard whole: without its listed rows, which go to the test split's record, or without
//! some columns.
//!
//! File: scripts/tools/identities_withhold.rs
//! Author: Ash Vardanian
//! Date: December 27, 2026

use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs::File;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use anyhow::{Context, Result, ensure};
use arrow::array::{BooleanArray, RecordBatch};
use arrow::compute::{concat_batches, filter_record_batch, take_record_batch};
use arrow::datatypes::{DataType, Schema};
use bytes::Bytes;
use corpus_tools::rows::name_rows;
use parquet::arrow::ArrowWriter;
use parquet::arrow::arrow_reader::{ArrowReaderMetadata, ArrowReaderOptions, ParquetRecordBatchReaderBuilder};
use parquet::arrow::arrow_writer::{ArrowRowGroupWriterFactory, ArrowWriterOptions, compute_leaves};
use parquet::basic::{Compression, ZstdLevel};
use parquet::column::writer::ColumnCloseResult;
use parquet::file::metadata::ParquetMetaData;
use parquet::file::properties::{EnabledStatistics, WriterProperties};
use parquet::schema::types::ColumnPath;

use crate::identities_append::{self, COLUMNS, RENAMED, Target};
use crate::identities_captions::{self, Edits};
use crate::identities_name::Names;

/// The rows to withhold of each shard, with their fingerprints.
pub type Cuts = HashMap<String, BTreeMap<usize, String>>;

/// Columns that count rows of their own shard, and would point past a removed one.
const ROW_NUMBERS: [&str; 2] = ["partner_rows", "negative_indices"];

/// The named columns of a tab-separated list with a header.
pub fn read_list<const COUNT: usize>(list: &Path, names: [&str; COUNT]) -> Result<Vec<[String; COUNT]>> {
    let mut reader = csv::ReaderBuilder::new().delimiter(b'\t').from_path(list)?;
    let header = reader.headers()?.clone();
    let mut places = [0; COUNT];
    for (place, name) in places.iter_mut().zip(names) {
        let column = header.iter().position(|column| column == name);
        *place = column.with_context(|| format!("{} has no column {name}", list.display()))?;
    }
    reader.records().map(|line| Ok(line.map(|line| places.map(|place| line[place].into()))?)).collect()
}

pub fn read_cuts(lists: &[PathBuf]) -> Result<Cuts> {
    let mut cuts = Cuts::new();
    for list in lists {
        for [shard, row, fingerprint] in read_list(list, ["shard", "row", "row_sha256"])? {
            let row = row.parse().with_context(|| format!("{}: row {row:?}", list.display()))?;
            let place = format!("row {row} of {shard}");
            let old = cuts.entry(shard).or_default().insert(row, fingerprint.clone());
            ensure!(old.is_none_or(|old| old == fingerprint), "{place} has two fingerprints");
        }
    }
    Ok(cuts)
}

/// Where the withheld rows of a training shard are kept.
pub fn record_key(key: &str) -> Result<String> {
    let parts: Vec<_> = key.split('/').collect();
    let [dataset, release, "train", file] = parts[..] else { anyhow::bail!("only training shards lose rows") };
    Ok(format!("{dataset}/{release}/test/excluded-overlap-{file}"))
}

pub fn properties(old: &ParquetMetaData) -> Result<WriterProperties> {
    let first = old.row_group(0);
    let compression = Compression::ZSTD(ZstdLevel::try_new(3)?);
    let row_bytes = old.row_groups().iter().map(|group| group.total_byte_size()).sum::<i64>()
        / old.file_metadata().num_rows().max(1);
    let mut properties = WriterProperties::builder()
        .set_compression(compression)
        .set_statistics_enabled(EnabledStatistics::Chunk)
        .set_offset_index_disabled(true)
        .set_max_row_group_row_count(None)
        // Pages are cut between such batches, and a thousand films would make a page of a gigabyte
        .set_write_batch_size(((1 << 20) / row_bytes.max(1)).clamp(1, 1024) as usize);
    for chunk in first.columns() {
        let path = chunk.column_path().clone();
        properties = properties.set_column_dictionary_enabled(path.clone(), chunk.dictionary_page_offset().is_some());
        if chunk.compression() == Compression::UNCOMPRESSED {
            properties = properties.set_column_compression(path, Compression::UNCOMPRESSED);
        }
    }
    for name in COLUMNS {
        let path = ColumnPath::from(name);
        properties = properties
            .set_column_dictionary_enabled(path.clone(), false)
            .set_column_statistics_enabled(path, EnabledStatistics::None);
    }
    Ok(properties.build())
}

pub struct Cut<'a> {
    /// The whole old shard, as a file and as its bytes.
    pub path: &'a Path,
    pub bytes: Bytes,
    pub old: &'a ArrowReaderMetadata,
    pub rows: &'a BTreeMap<usize, String>,
    pub edits: &'a Edits,
}

impl Cut<'_> {
    /// Refuses the shard unless every listed row is still the one that was compared with the tests.
    pub fn check_rows(&self) -> Result<()> {
        let total = self.old.metadata().file_metadata().num_rows() as usize;
        ensure!(self.rows.keys().all(|&row| row < total), "a listed row is past its end");
        ensure!(self.rows.len() < total, "every one of its rows is listed");
        for name in ROW_NUMBERS {
            ensure!(self.old.schema().column_with_name(name).is_none(), "its column {name} counts rows");
        }
        let rows: Vec<_> = self.rows.keys().copied().collect();
        let names = name_rows(self.path, &rows)?;
        for (row, fingerprint) in self.rows {
            let found = &names[row].fingerprint;
            ensure!(found == fingerprint, "row {row} is {found} now, and {fingerprint} in the list");
        }
        Ok(())
    }

    fn read_group(&self, group: usize) -> Result<RecordBatch> {
        let reader = ParquetRecordBatchReaderBuilder::new_with_metadata(self.bytes.clone(), self.old.clone());
        let rows = self.old.metadata().row_group(group).num_rows() as usize;
        let mut reader = reader.with_row_groups(vec![group]).with_batch_size(rows).build()?;
        let batch = reader.next().context("a row group is empty")??;
        ensure!(batch.num_rows() == rows, "a row group reads short");
        Ok(batch)
    }

    /// Writes the shard without the rows, and returns them as they stood. Row groups that change
    /// nothing keep their bytes.
    pub fn write(&self, target: &Target, names: &Names, output: File) -> Result<RecordBatch> {
        let old = self.old.metadata();
        let (arrow, parquet) = (&target.arrow, &target.parquet);
        let kept_leaves = identities_append::kept_leaves(old.file_metadata().schema_descr(), &target.kept);
        let options = ArrowWriterOptions::new()
            .with_properties(properties(old)?)
            .with_parquet_schema(parquet.as_ref().clone())
            .with_schema_root(parquet.root_schema().name().into());
        let writer = ArrowWriter::try_new_with_options(output, arrow.clone(), options)?;
        let (mut file, writers): (_, ArrowRowGroupWriterFactory) = writer.into_serialized_writer()?;
        let mut withheld = Vec::new();
        for (group, rows) in identities_append::groups(old).into_iter().enumerate() {
            let cut: Vec<_> = self.rows.range(rows.clone()).map(|(row, _)| row - rows.start).collect();
            if cut.len() == rows.len() {
                withheld.push(self.read_group(group)?);
                continue;
            }
            let kept: BooleanArray = (0..rows.len()).map(|row| Some(cut.binary_search(&row).is_err())).collect();
            let mut leaves = writers.create_column_writers(file.flushed_row_groups().len())?.into_iter();
            let mut out = file.next_row_group()?;
            let mut columns = Vec::new();
            let edit = self.edits.get(&group);
            if cut.is_empty() && edit.is_none() {
                for (at, &leaf) in kept_leaves.iter().enumerate() {
                    let chunk = old.row_group(group).column(leaf);
                    let close = ColumnCloseResult {
                        bytes_written: chunk.compressed_size() as u64,
                        rows_written: rows.len() as u64,
                        metadata: identities_append::describe(chunk, parquet.column(at), 0)?,
                        bloom_filter: None,
                        column_index: None,
                        offset_index: None,
                    };
                    out.append_column(&self.bytes, close)?;
                }
                leaves.by_ref().take(kept_leaves.len()).for_each(drop);
            } else {
                let batch = self.read_group(group)?;
                let at = arrow::array::UInt32Array::from_iter_values(cut.iter().map(|&row| row as u32));
                withheld.push(take_record_batch(&batch, &at)?);
                let batch = edit.map_or(Ok(batch.clone()), |changed| identities_captions::replace(&batch, changed))?;
                columns.extend(batch.project(&target.kept)?.columns().to_vec());
            }
            if target.adds {
                columns.extend(identities_append::arrays(names, rows.clone())?);
            }
            let fields = &arrow.fields()[arrow.fields().len() - columns.len()..];
            let batch = RecordBatch::try_new(Arc::new(Schema::new(fields.to_vec())), columns);
            // Only the UUIDs are left of a group that keeps its bytes, and nothing where it had
            // them before
            if fields.is_empty() {
                out.close()?;
                continue;
            }
            let batch = filter_record_batch(&batch?, &kept)?;
            for (field, column) in fields.iter().zip(batch.columns()) {
                for leaf in compute_leaves(field, column)? {
                    let mut writer = leaves.next().context("a column has no writer")?;
                    writer.write(&leaf)?;
                    writer.close()?.append_to_row_group(&mut out)?;
                }
            }
            out.close()?;
        }
        let metadata = file.finish()?;
        let left = old.file_metadata().num_rows() as usize - self.rows.len();
        ensure!(metadata.file_metadata().num_rows() as usize == left, "the shard holds another number of rows");
        Ok(concat_batches(self.old.schema(), &withheld)?)
    }
}

/// The names of the rows that stay.
pub fn keep(names: Names, cut: &BTreeMap<usize, String>) -> Names {
    let kept = |uuids: Vec<_>| {
        uuids.into_iter().enumerate().filter(|(row, _)| !cut.contains_key(row)).map(|(_, uuid)| uuid).collect()
    };
    Names { items: kept(names.items), sources: kept(names.sources) }
}

/// Withheld rows as they stood before they had names, since those kept earlier have none.
fn unnamed(batch: &RecordBatch) -> Result<RecordBatch> {
    let schema = batch.schema();
    let is_named = |name: &str| {
        COLUMNS.contains(&name) && schema.field_with_name(name).unwrap().data_type() == &DataType::FixedSizeBinary(16)
    };
    let kept: Vec<_> = (0..schema.fields().len()).filter(|&at| !is_named(schema.field(at).name())).collect();
    let batch = batch.project(&kept)?;
    if kept.len() == schema.fields().len() || schema.column_with_name(RENAMED.1).is_none() {
        return Ok(batch);
    }
    let back = |field: &Arc<arrow::datatypes::Field>| match field.name() == RENAMED.1 {
        true => Arc::new(field.as_ref().clone().with_name(RENAMED.0)),
        false => field.clone(),
    };
    let fields: Vec<_> = batch.schema().fields().iter().map(back).collect();
    Ok(RecordBatch::try_new(Arc::new(Schema::new(fields)), batch.columns().to_vec())?)
}

/// The record of withheld rows with these added, or nothing if it holds them all.
///
/// A pass that stopped between the record and the shard finds its rows here again, by their
/// fingerprints.
pub fn record(
    withheld: &RecordBatch,
    fingerprints: impl Iterator<Item = String>,
    old: Option<(&Path, Bytes)>,
) -> Result<Option<Bytes>> {
    let mut new = unnamed(withheld)?;
    let mut batches = Vec::new();
    if let Some((path, bytes)) = old {
        let metadata = ArrowReaderMetadata::load(&bytes, ArrowReaderOptions::new())?;
        let rows: Vec<_> = (0..metadata.metadata().file_metadata().num_rows() as usize).collect();
        let known: HashSet<_> = name_rows(path, &rows)?.into_values().map(|name| name.fingerprint).collect();
        let is_new: BooleanArray = fingerprints.map(|name| Some(!known.contains(&name))).collect();
        new = filter_record_batch(&new, &is_new)?;
        if new.num_rows() == 0 {
            return Ok(None);
        }
        for batch in ParquetRecordBatchReaderBuilder::new_with_metadata(bytes, metadata).build()? {
            let batch = batch?;
            let columns =
                new.schema().fields().iter().map(|field| batch.column_by_name(field.name()).cloned()).collect();
            let columns: Option<Vec<_>> = columns;
            let columns = columns.filter(|columns| columns.len() == batch.num_columns());
            batches.push(RecordBatch::try_new(new.schema(), columns.context("its withheld rows have other columns")?)?);
        }
    }
    batches.push(new.clone());
    let properties = WriterProperties::builder()
        .set_compression(Compression::ZSTD(ZstdLevel::try_new(3)?))
        .set_offset_index_disabled(true)
        .set_statistics_enabled(EnabledStatistics::Chunk);
    let mut record = Vec::new();
    let mut writer = ArrowWriter::try_new(&mut record, new.schema(), Some(properties.build()))?;
    for batch in &batches {
        writer.write(batch)?;
    }
    writer.close()?;
    Ok(Some(record.into()))
}

#[cfg(test)]
mod tests {
    use arrow::array::{ArrayRef, AsArray, StringArray};

    use super::*;

    fn shard(path: &Path, texts: &[&str]) -> Bytes {
        let column = Arc::new(StringArray::from(texts.to_vec())) as ArrayRef;
        let batch = RecordBatch::try_from_iter([("answer", column)]).unwrap();
        let mut writer = ArrowWriter::try_new(File::create(path).unwrap(), batch.schema(), None).unwrap();
        for at in (0..texts.len()).step_by(2) {
            writer.write(&batch.slice(at, 2.min(texts.len() - at))).unwrap();
            writer.flush().unwrap();
        }
        writer.close().unwrap();
        crate::identities_store::map(path).unwrap()
    }

    fn texts(shard: Bytes) -> Vec<String> {
        let reader = ParquetRecordBatchReaderBuilder::try_new(shard).unwrap().build().unwrap();
        let batches: Vec<_> = reader.map(Result::unwrap).collect();
        batches.iter().flat_map(|batch| batch["answer"].as_string::<i32>().iter().flatten()).map(String::from).collect()
    }

    #[test]
    fn listed_rows_move_once_and_changed_rows_not_at_all() {
        let folder = tempfile::tempdir().unwrap();
        let path = folder.path().join("old");
        let bytes = shard(&path, &["a", "b", "c", "d", "e"]);
        let old = ArrowReaderMetadata::load(&bytes, ArrowReaderOptions::new()).unwrap();
        let fingerprints = name_rows(&path, &[2, 4]).unwrap();
        let cut = |listed: &[(usize, usize)]| {
            listed.iter().map(|&(row, like)| (row, fingerprints[&like].fingerprint.clone())).collect::<BTreeMap<_, _>>()
        };
        let (rows, wrong) = (cut(&[(2, 2), (4, 4)]), cut(&[(2, 4)]));
        assert!(
            Cut { path: &path, bytes: bytes.clone(), old: &old, rows: &wrong, edits: &Edits::new() }
                .check_rows()
                .is_err()
        );
        let cut = Cut { path: &path, bytes, old: &old, rows: &rows, edits: &Edits::new() };
        cut.check_rows().unwrap();
        let named = Target::same(&old);

        let new = folder.path().join("new");
        let withheld = cut.write(&named, &Names::default(), File::create(&new).unwrap()).unwrap();
        assert_eq!(texts(crate::identities_store::map(&new).unwrap()), ["a", "b", "d"]);

        let known_path = folder.path().join("known");
        let known = shard(&known_path, &["z", "c"]);
        let record = record(&withheld, rows.values().cloned(), Some((&known_path, known))).unwrap().unwrap();
        assert_eq!(texts(record), ["z", "c", "e"]);
    }
}
