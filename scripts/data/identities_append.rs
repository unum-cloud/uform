//! Adds the two columns behind a shard's old bytes: their pages, then a footer that lists old and
//! new chunks.
//!
//! File: scripts/data/identities_append.rs
//! Author: Ash Vardanian
//! Date: December 27, 2026

use std::ops::Range;
use std::sync::Arc;

use anyhow::{Result, bail, ensure};
use arrow::array::{ArrayRef, AsArray, FixedSizeBinaryArray, RecordBatch};
use arrow::datatypes::{DataType, Field, Fields, Schema, SchemaRef};
use bytes::Bytes;
use parquet::arrow::arrow_reader::{ArrowReaderMetadata, ArrowReaderOptions, ParquetRecordBatchReaderBuilder};
use parquet::arrow::{ARROW_SCHEMA_META_KEY, ArrowSchemaConverter, ArrowWriter, ProjectionMask, encode_arrow_schema};
use parquet::basic::{Compression, ZstdLevel};
use parquet::file::metadata::{
    ColumnChunkMetaData, FileMetaData, KeyValue, ParquetMetaData, ParquetMetaDataWriter, RowGroupMetaData,
};
use parquet::file::properties::{EnabledStatistics, WriterProperties};
use parquet::schema::types::{ColumnDescPtr, SchemaDescPtr, SchemaDescriptor, Type};

use crate::identities_name::{Names, ORIGINAL, Uuid};
use crate::identities_store::Pieces;

pub const COLUMNS: [&str; 2] = ["item", "source"];
/// The name of a corpus stood under `source` before the UUIDs did.
pub const RENAMED: (&str, &str) = ("source", "corpus");

/// A shard's schema after the pass, in both of its forms.
pub struct Target {
    pub arrow: SchemaRef,
    pub parquet: SchemaDescPtr,
    pub renames: bool,
    /// Which of the old columns stay, by their places at the top level.
    pub kept: Vec<usize>,
}

fn uuid_type() -> DataType {
    DataType::FixedSizeBinary(16)
}

/// The schema that the shard gets, or nothing if it has both columns already.
pub fn target(old: &ArrowReaderMetadata) -> Result<Option<Target>> {
    let schema = old.schema();
    let kind = |name: &str| schema.column_with_name(name).map(|(_, field)| field.data_type());
    if COLUMNS.iter().all(|name| kind(name) == Some(&uuid_type())) {
        return Ok(None);
    }
    let renames = matches!(kind(RENAMED.0), Some(DataType::Utf8 | DataType::LargeUtf8));
    for name in COLUMNS {
        match kind(name) {
            Some(kind) if !(renames && name == RENAMED.0) => bail!("its column {name} is {kind}"),
            _ => {}
        }
    }
    ensure!(!renames || kind(RENAMED.1).is_none(), "it has both columns {} and {}", RENAMED.0, RENAMED.1);
    let renamed = |field: &Arc<Field>| match renames && field.name() == RENAMED.0 {
        true => Arc::new(field.as_ref().clone().with_name(RENAMED.1)),
        false => field.clone(),
    };
    let kept: Vec<_> = (0..schema.fields().len()).filter(|&at| schema.field(at).name() != ORIGINAL).collect();
    let mut fields: Vec<_> = kept.iter().map(|&at| renamed(&schema.fields()[at])).collect();
    fields.extend(COLUMNS.map(|name| Arc::new(Field::new(name, uuid_type(), false))));
    let mut metadata = schema.metadata().clone();
    // It lists the columns once more, and its readers trust it over the file
    metadata.remove("huggingface");
    let arrow = Arc::new(Schema::new_with_metadata(fields, metadata));

    let converted = ArrowSchemaConverter::new().convert(&arrow)?;
    let root = old.parquet_schema().root_schema();
    let mut fields: Vec<_> = kept.iter().map(|&at| root.get_fields()[at].clone()).collect();
    for field in converted.root_schema().get_fields() {
        match fields.iter().position(|old| renames && field.name() == RENAMED.1 && old.name() == RENAMED.0) {
            Some(at) => fields[at] = field.clone(),
            None if COLUMNS.contains(&field.name()) => fields.push(field.clone()),
            None => {}
        }
    }
    let root = Type::group_type_builder(root.name()).with_fields(fields).build()?;
    let parquet = Arc::new(SchemaDescriptor::new(Arc::new(root)));
    for (at, new) in kept_leaves(old.parquet_schema(), &kept).into_iter().zip(parquet.columns()) {
        let old = old.parquet_schema().column(at);
        let same = (old.physical_type(), old.max_def_level(), old.max_rep_level())
            == (new.physical_type(), new.max_def_level(), new.max_rep_level());
        ensure!(same, "its column {} would change", old.path());
    }
    Ok(Some(Target { arrow, parquet, renames, kept }))
}

/// The places of the chunks that belong to the kept columns.
pub fn kept_leaves(schema: &SchemaDescriptor, kept: &[usize]) -> Vec<usize> {
    (0..schema.num_columns()).filter(|&leaf| kept.contains(&schema.get_column_root_idx(leaf))).collect()
}

/// The same chunk under another description, further into the file.
pub fn describe(chunk: &ColumnChunkMetaData, description: ColumnDescPtr, shift: i64) -> Result<ColumnChunkMetaData> {
    let mut moved = ColumnChunkMetaData::builder(description)
        .set_compression_codec(chunk.compression_codec())
        .set_encodings_mask(*chunk.encodings_mask())
        .set_num_values(chunk.num_values())
        .set_total_compressed_size(chunk.compressed_size())
        .set_total_uncompressed_size(chunk.uncompressed_size())
        .set_data_page_offset(chunk.data_page_offset() + shift)
        .set_dictionary_page_offset(chunk.dictionary_page_offset().map(|at| at + shift))
        .set_index_page_offset(chunk.index_page_offset().map(|at| at + shift))
        .set_bloom_filter_offset(chunk.bloom_filter_offset().map(|at| at + shift))
        .set_bloom_filter_length(chunk.bloom_filter_length())
        .set_column_index_offset(chunk.column_index_offset().map(|at| at + shift))
        .set_column_index_length(chunk.column_index_length())
        .set_offset_index_offset(chunk.offset_index_offset().map(|at| at + shift))
        .set_offset_index_length(chunk.offset_index_length())
        .set_unencoded_byte_array_data_bytes(chunk.unencoded_byte_array_data_bytes())
        .set_repetition_level_histogram(chunk.repetition_level_histogram().cloned())
        .set_definition_level_histogram(chunk.definition_level_histogram().cloned());
    if let Some(statistics) = chunk.statistics() {
        moved = moved.set_statistics(statistics.clone());
    }
    if let Some(statistics) = chunk.page_encoding_stats() {
        moved = moved.set_page_encoding_stats(statistics.clone());
    }
    Ok(moved.build()?)
}

pub fn arrays(names: &Names, rows: Range<usize>) -> Result<Vec<ArrayRef>> {
    let array = |uuids: &[Uuid]| anyhow::Ok(Arc::new(FixedSizeBinaryArray::try_from_iter(uuids.iter())?) as ArrayRef);
    Ok(vec![array(&names.items[rows.clone()])?, array(&names.sources[rows])?])
}

/// Hashes hold nothing to look up, so a dictionary or bounds would only add to them.
pub fn uuid_properties() -> Result<WriterProperties> {
    Ok(WriterProperties::builder()
        .set_compression(Compression::ZSTD(ZstdLevel::try_new(3)?))
        .set_dictionary_enabled(false)
        .set_statistics_enabled(EnabledStatistics::None)
        .set_offset_index_disabled(true)
        .set_max_row_group_row_count(None)
        .build())
}

/// The row ranges of the shard's row groups.
pub fn groups(metadata: &ParquetMetaData) -> Vec<Range<usize>> {
    let mut end = 0;
    let range = |group: &RowGroupMetaData| {
        end += group.num_rows() as usize;
        end - group.num_rows() as usize..end
    };
    metadata.row_groups().iter().map(range).collect()
}

/// What follows the first `body` bytes of the old shard: the pages of the two columns and the new
/// footer.
pub fn tail(old: &ParquetMetaData, target: &Target, names: &Names, body: u64) -> Result<Bytes> {
    let fields: Fields = COLUMNS.map(|name| Field::new(name, uuid_type(), false)).to_vec().into();
    let schema = Arc::new(Schema::new(fields));
    let mut tail = Vec::new();
    let mut writer = ArrowWriter::try_new(&mut tail, schema.clone(), Some(uuid_properties()?))?;
    let mut pages = 0;
    for rows in groups(old) {
        ensure!(!rows.is_empty(), "it has a row group without rows");
        writer.write(&RecordBatch::try_new(schema.clone(), arrays(names, rows)?)?)?;
        writer.flush()?;
        pages = writer.bytes_written();
    }
    let added = writer.close()?;
    // The small file starts with four magic bytes, which are not carried over
    tail.truncate(pages);
    tail.drain(..4);
    let shift = body as i64 - 4;

    let descriptions = target.parquet.columns();
    let mut groups = Vec::with_capacity(old.num_row_groups());
    for (old, added) in old.row_groups().iter().zip(added.row_groups()) {
        let old_chunks = old.columns().iter().map(|chunk| (chunk, 0));
        let chunks = old_chunks.chain(added.columns().iter().map(|chunk| (chunk, shift)));
        let chunks: Result<Vec<_>> =
            chunks.zip(descriptions).map(|((chunk, shift), to)| describe(chunk, to.clone(), shift)).collect();
        let mut group = RowGroupMetaData::builder(target.parquet.clone())
            .set_num_rows(old.num_rows())
            .set_total_byte_size(old.total_byte_size() + added.total_byte_size())
            .set_sorting_columns(old.sorting_columns().cloned())
            .set_column_metadata(chunks?);
        if let Some(at) = old.file_offset() {
            group = group.set_file_offset(at);
        }
        if let Some(ordinal) = old.ordinal() {
            group = group.set_ordinal(ordinal);
        }
        groups.push(group.build()?);
    }
    let file = old.file_metadata();
    let kept = file.key_value_metadata().into_iter().flatten().filter(|pair| pair.key != ARROW_SCHEMA_META_KEY);
    let mut pairs: Vec<_> = kept.filter(|pair| pair.key != "huggingface").cloned().collect();
    pairs.push(KeyValue::new(ARROW_SCHEMA_META_KEY.into(), encode_arrow_schema(&target.arrow)));
    let created_by = file.created_by().map(String::from);
    let file =
        FileMetaData::new(file.version(), file.num_rows(), created_by, Some(pairs), target.parquet.clone(), None);
    ParquetMetaDataWriter::new(&mut tail, &ParquetMetaData::new(file, groups)).finish()?;
    Ok(tail.into())
}

/// Reads both columns back from a finished shard and compares them, before anything is replaced.
pub fn check(pieces: Pieces, names: &Names, rows: usize) -> Result<()> {
    let metadata = ArrowReaderMetadata::load(&pieces, ArrowReaderOptions::new())?;
    let mask = ProjectionMask::columns(metadata.parquet_schema(), COLUMNS);
    let mut at = 0;
    for batch in ParquetRecordBatchReaderBuilder::new_with_metadata(pieces, metadata).with_projection(mask).build()? {
        let batch = batch?;
        for (name, uuids) in COLUMNS.iter().zip([&names.items, &names.sources]) {
            let column = batch.column_by_name(name).unwrap().as_fixed_size_binary();
            let same = (0..batch.num_rows()).all(|row| column.value(row) == uuids[at + row]);
            ensure!(same, "the column {name} reads differently from what was written");
        }
        at += batch.num_rows();
    }
    ensure!(at == rows, "{at} rows read back, not {rows}");
    Ok(())
}

#[cfg(test)]
mod tests {
    use arrow::array::StringArray;

    use super::*;
    use crate::identities_name::Kind;

    #[test]
    fn an_extended_shard_keeps_its_old_bytes() {
        let text = |texts: [&str; 3]| Arc::new(StringArray::from(texts.to_vec())) as ArrayRef;
        let columns = [("english", text(["one", "two", "one"])), ("source", text(["corpus", "corpus", "other"]))];
        let batch = RecordBatch::try_from_iter(columns).unwrap();
        let mut old = Vec::new();
        let mut writer = ArrowWriter::try_new(&mut old, batch.schema(), None).unwrap();
        writer.write(&batch.slice(0, 2)).unwrap();
        writer.flush().unwrap();
        writer.write(&batch.slice(2, 1)).unwrap();
        writer.close().unwrap();

        let old = Bytes::from(old);
        let footer = ArrowReaderMetadata::load(&old, ArrowReaderOptions::new()).unwrap();
        let body = old.len() - 8 - u32::from_le_bytes(old[old.len() - 8..][..4].try_into().unwrap()) as usize;
        let mut names = Names::default();
        Kind::of(footer.schema(), None).unwrap().name(&batch, &mut names).unwrap();
        assert_eq!(names.items[0], names.items[2]);
        let target = target(&footer).unwrap().unwrap();
        let tail = tail(footer.metadata(), &target, &names, body as u64).unwrap();
        let new = Bytes::from([&old[..body], &tail].concat());
        check(Pieces { size: new.len() as u64, parts: vec![(0, new.clone())] }, &names, 3).unwrap();

        let reader = ParquetRecordBatchReaderBuilder::try_new(new).unwrap();
        assert!(
            super::target(&ArrowReaderMetadata::try_new(reader.metadata().clone(), Default::default()).unwrap())
                .unwrap()
                .is_none()
        );
        let read = reader.build().unwrap().next().unwrap().unwrap();
        assert_eq!(read.column_by_name("english"), batch.column_by_name("english"));
        assert_eq!(read.column_by_name("corpus"), batch.column_by_name("source"));
        assert_eq!(read.schema().field_with_name("source").unwrap().data_type(), &uuid_type());
    }
}
