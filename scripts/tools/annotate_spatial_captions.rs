//! Writes the spatial captions that Action Genome's labels give the clips of Charades, each with a
//! twin that exchanges the places of its two objects, as a list that `rewrite_bucket_shards write`
//! appends.
//!
//! `scripts/datasets/charades.rs` reads the labels and writes the sentences. This tool reads the
//! shards, finds the frame rate of each clip's video track in its own MP4, and writes the list:
//!
//!     shard                     string        the shard's path under `--input`
//!     row                       int64         the row in the shard
//!     row_sha256                string        the row's fingerprint, as every list names it
//!     spatial_captions          list<string>  the sentences, in the order of their frames
//!     swapped_spatial_captions  list<string>  each sentence with the two places exchanged
//!
//! Only rows with a sentence are listed.
//!
//! File: scripts/tools/annotate_spatial_captions.rs
//! Author: Ash Vardanian
//! Date: December 28, 2026

use std::fs::{self, File};
use std::num::NonZeroUsize;
use std::path::PathBuf;
use std::sync::Arc;

use anyhow::{Context, Result, bail, ensure};
use arrow::array::{Array, ArrayRef, AsArray, Int64Array, ListBuilder, RecordBatch, StringArray, StringBuilder};
use arrow::datatypes::{DataType, Field, Float64Type, Schema, SchemaRef};
use clap::{Args, Parser, Subcommand};
use corpus_tools::datasets::charades::{CaptionScratch, Clip, Labels};
use corpus_tools::library::worker_pools_and_footprint::{self, Footprint};
use corpus_tools::library::{parquet_and_tar_shards, row_keys_and_fingerprints};
use forkunion as fu;
use parquet::arrow::ProjectionMask;
use parquet::arrow::arrow_reader::{ArrowReaderMetadata, ParquetRecordBatchReaderBuilder};
use parquet::file::metadata::RowGroupMetaData;

/// The columns of a shard that the sentences need.
const COLUMNS: [&str; 4] = ["mp4", "video_id", "start_time", "end_time"];
const ROWS_IN_GROUP: usize = 1 << 16;

#[derive(Parser)]
#[command(about = "Writes annotations that outside labels give the rows of training shards")]
struct Arguments {
    #[command(subcommand)]
    verb: Verb,
}

#[derive(Subcommand)]
enum Verb {
    /// Writes the spatial captions of Action Genome's labels for the clips of Charades.
    SpatialCaptions(SpatialCaptions),
}

#[derive(Args)]
struct SpatialCaptions {
    /// Action Genome's `object_bbox_and_relationship.pkl`, read only if it is the file checked.
    #[arg(long)]
    labels: PathBuf,
    /// A folder laid out like the bucket, which is only read.
    #[arg(long)]
    input: PathBuf,
    /// The list to write, in Parquet.
    #[arg(long)]
    output: PathBuf,
    /// Workers, each on one row group at a time; by default every core the process may run on.
    #[arg(long)]
    threads: Option<NonZeroUsize>,
    /// Folders or globs of shards under `--input`, as `charades/v4/train`.
    #[arg(required = true)]
    shards: Vec<String>,
}

/// A shard and its footer.
struct Shard {
    /// Its path under `--input`, as the lists name it.
    key: String,
    path: PathBuf,
    footer: ArrowReaderMetadata,
}

/// A row group of a shard, the unit a worker takes.
struct Task {
    shard: usize,
    group: usize,
    first_row: usize,
}

/// What a worker owns: its scratch, the listed rows of each task by its place, what failed, and the
/// bytes it read.
#[derive(Default)]
struct Worker {
    scratch: CaptionScratch,
    listed: Vec<(usize, RecordBatch)>,
    failures: Vec<anyhow::Error>,
    read: u64,
}

/// The contents of the boxes of a kind inside `parent`, a box of an MP4 or the whole of it: a size
/// of 1 is followed by 64 bits, a size of 0 runs to the end, and a box is cut at its parent's end.
fn boxes<'a>(mut parent: &'a [u8], kind: &'a [u8; 4]) -> impl Iterator<Item = &'a [u8]> {
    let next = std::iter::from_fn(move || {
        let (size, rest) = parent.split_first_chunk::<4>()?;
        let found = rest.first_chunk::<4>()?;
        let (size, start) = match u32::from_be_bytes(*size) {
            0 => (parent.len(), 8),
            1 => (usize::try_from(u64::from_be_bytes(*parent.get(8..)?.first_chunk()?)).ok()?, 16),
            size => (usize::try_from(size).ok()?, 8),
        };
        let content = parent.get(start..size.min(parent.len()))?;
        parent = &parent[size.min(parent.len())..];
        Some((found == kind, content))
    });
    next.filter_map(|(is_kind, content)| is_kind.then_some(content))
}

/// The mean frame rate of the first video track.
fn frames_per_second(mp4: &[u8]) -> Result<f64> {
    let word = |content: &[u8], at: usize| -> Result<u32> {
        let word = content.get(at..).and_then(|rest| rest.first_chunk());
        Ok(u32::from_be_bytes(*word.with_context(|| format!("a box of {} bytes is cut short", content.len()))?))
    };
    let tracks = boxes(mp4, b"moov").flat_map(|movie| boxes(movie, b"trak"));
    for media in tracks.flat_map(|track| boxes(track, b"mdia")) {
        let handler = boxes(media, b"hdlr").next().context("a track has no hdlr")?;
        if handler.get(8..12) != Some(b"vide") {
            continue;
        }
        let header = boxes(media, b"mdhd").next().context("a video track has no mdhd")?;
        let version = *header.first().context("the mdhd is empty")?;
        let timescale = u64::from(word(header, if version != 0 { 20 } else { 12 })?);
        ensure!(timescale > 0, "the video track has the timescale 0");
        let tables = boxes(media, b"minf").flat_map(|information| boxes(information, b"stbl"));
        let table = tables.flat_map(|table| boxes(table, b"stts")).next().context("a video track has no stts")?;
        let (count, entries) = (usize::try_from(word(table, 4)?)?, table[8..].as_chunks::<8>().0);
        let entries = entries.get(..count);
        let (mut samples, mut duration) = (0u64, 0u64);
        for entry in entries.with_context(|| format!("the stts ends before its {count} entries"))? {
            let (count, delta) = (u64::from(word(entry, 0)?), u64::from(word(entry, 4)?));
            samples = samples.checked_add(count).context("the stts counts too many frames")?;
            duration = duration.checked_add(count * delta).context("the stts lasts too long")?;
        }
        // Exact integers, so the division rounds once.
        let is_exact = u128::from(timescale) * u128::from(samples) < 1 << 53 && duration < 1 << 53;
        ensure!(is_exact && duration > 0, "the video track lasts {duration} of {timescale} for {samples} frames");
        return Ok((timescale * samples) as f64 / duration as f64);
    }
    bail!("the MP4 has no video track")
}

fn text_field() -> Field {
    Field::new("element", DataType::Utf8, true)
}

fn schema() -> SchemaRef {
    let list = |name| Field::new_list(name, text_field(), true);
    Arc::new(Schema::new(vec![
        Field::new("shard", DataType::Utf8, false),
        Field::new("row", DataType::Int64, false),
        Field::new("row_sha256", DataType::Utf8, false),
        list("spatial_captions"),
        list("swapped_spatial_captions"),
    ]))
}

/// The bytes of the row group's column chunks that the mask reads.
fn chunk_bytes(group: &RowGroupMetaData, mask: &ProjectionMask) -> Result<u64> {
    let chunks = group.columns().iter().enumerate().filter(|&(leaf, _)| mask.leaf_included(leaf));
    Ok(chunks.map(|(_, chunk)| u64::try_from(chunk.compressed_size())).sum::<Result<_, _>>()?)
}

fn column<'a>(batch: &'a RecordBatch, name: &str) -> Result<&'a ArrayRef> {
    let column = batch.column_by_name(name).with_context(|| format!("no column {name}"))?;
    ensure!(column.null_count() == 0, "a row has no {name}");
    Ok(column)
}

/// The rows of a row group that get sentences, as the list holds them; counts the bytes it reads.
fn caption_group(
    labels: &Labels,
    shard: &Shard,
    task: &Task,
    schema: &SchemaRef,
    scratch: &mut CaptionScratch,
    read: &mut u64,
) -> Result<RecordBatch> {
    let open = || -> Result<_> {
        Ok(ParquetRecordBatchReaderBuilder::new_with_metadata(File::open(&shard.path)?, shard.footer.clone()))
    };
    let group = shard.footer.metadata().row_group(task.group);
    let mask = ProjectionMask::columns(shard.footer.parquet_schema(), COLUMNS);
    *read += chunk_bytes(group, &mask)?;
    let rows_in_group = usize::try_from(group.num_rows())?;
    let reader = open()?.with_projection(mask).with_row_groups(vec![task.group]).with_batch_size(rows_in_group.max(1));
    let (mut row, mut rows) = (task.first_row, Vec::new());
    let mut lists = [(); 2].map(|_| ListBuilder::new(StringBuilder::new()).with_field(text_field()));
    for batch in reader.build()? {
        let batch = batch?;
        let films = column(&batch, "mp4")?.as_binary_opt::<i32>().context("mp4 is no binary column")?;
        let videos = column(&batch, "video_id")?.as_string_opt::<i32>().context("video_id is no text")?;
        let starts =
            column(&batch, "start_time")?.as_primitive_opt::<Float64Type>().context("start_time is no double")?;
        let ends = column(&batch, "end_time")?.as_primitive_opt::<Float64Type>().context("end_time is no double")?;
        for at in 0..batch.num_rows() {
            let frames_per_second = frames_per_second(films.value(at)).with_context(|| format!("row {row}"))?;
            let clip =
                Clip { video: videos.value(at), start: starts.value(at), end: ends.value(at), frames_per_second };
            let count = labels.caption(&clip, scratch);
            row += 1;
            if count == 0 {
                continue;
            }
            rows.push(row - 1);
            for (list, texts) in lists.iter_mut().zip([&scratch.sentences, &scratch.twins]) {
                texts[..count].iter().for_each(|text| list.values().append_value(text));
                list.append(true);
            }
        }
    }
    if rows.is_empty() {
        return Ok(RecordBatch::new_empty(schema.clone()));
    }
    let printed = row_keys_and_fingerprints::printed_columns(shard.footer.schema(), shard.footer.parquet_schema());
    *read += chunk_bytes(group, &printed)?;
    let names = row_keys_and_fingerprints::fingerprint_rows_of(open()?, &rows)?;
    let fingerprints: StringArray =
        rows.iter().map(|row| names.get(row).map(|name| name.fingerprint.as_str())).collect();
    ensure!(fingerprints.null_count() == 0, "a listed row has no fingerprint");
    let [spatial, swapped] = lists.map(|mut list| Arc::new(list.finish()) as ArrayRef);
    let columns: Vec<ArrayRef> = vec![
        Arc::new(StringArray::from_iter_values(std::iter::repeat_n(&shard.key, rows.len()))),
        Arc::new(rows.iter().map(|&row| i64::try_from(row)).collect::<Result<Int64Array, _>>()?),
        Arc::new(fingerprints),
        spatial,
        swapped,
    ];
    Ok(RecordBatch::try_new(schema.clone(), columns)?)
}

fn spatial_captions(arguments: &SpatialCaptions, footprint: &mut Footprint) -> Result<()> {
    let labels = Labels::read(&arguments.labels, footprint)?;
    let patterns: Vec<String> = arguments
        .shards
        .iter()
        .map(|pattern| match arguments.input.join(pattern).is_dir() {
            true => format!("{pattern}/*.parquet"),
            false => pattern.clone(),
        })
        .collect();
    let (mut opened, mut tasks) = (Vec::new(), Vec::new());
    for path in parquet_and_tar_shards::find_shards(&arguments.input, &patterns)? {
        let key = path.strip_prefix(&arguments.input)?.to_str().context("a shard's name is not UTF-8")?.to_string();
        let footer = ArrowReaderMetadata::load(&File::open(&path)?, Default::default())?;
        let mut first_row = 0;
        for (group, metadata) in footer.metadata().row_groups().iter().enumerate() {
            tasks.push(Task { shard: opened.len(), group, first_row });
            first_row += usize::try_from(metadata.num_rows())?;
        }
        opened.push(Shard { key, path, footer });
    }
    let schema = schema();
    let mut pool = worker_pools_and_footprint::spawn(arguments.threads)?;
    let mut workers: Vec<Worker> = (0..pool.threads_count()).map(|_| Worker::default()).collect();
    let groups = fu::ParallelRange::new(0..tasks.len());
    fu::fold_with_scratch(&mut pool, groups, fu::DynamicScheduler, &mut workers, |worker, at, _, _| {
        let task = &tasks[at];
        let Worker { scratch, listed, failures, read } = worker;
        match caption_group(&labels, &opened[task.shard], task, &schema, scratch, read) {
            Ok(batch) => listed.push((at, batch)),
            Err(error) => {
                let place = format!("row group {} of {}", task.group, opened[task.shard].key);
                failures.push(error.context(place));
            }
        }
    })?;
    footprint.read += workers.iter().map(|worker| worker.read).sum::<u64>();
    let failures = workers.iter().flat_map(|worker| &worker.failures);
    let failed = failures.inspect(|error| eprintln!("failed\t{error:#}")).count();
    ensure!(failed == 0, "{failed} row groups failed");
    let mut listed: Vec<_> = workers.into_iter().flat_map(|worker| worker.listed).collect();
    listed.sort_unstable_by_key(|&(task, _)| task);

    let mut writer = parquet_and_tar_shards::writer(File::create(&arguments.output)?, schema.clone(), ROWS_IN_GROUP)?;
    for (_, batch) in &listed {
        writer.write(batch)?;
    }
    writer.close()?;
    footprint.written += fs::metadata(&arguments.output)?.len();
    let rows: i64 = opened.iter().map(|shard| shard.footer.metadata().file_metadata().num_rows()).sum();
    let sentences: usize = listed.iter().map(|(_, batch)| batch.column(3).as_list::<i32>().values().len()).sum();
    let listed: usize = listed.iter().map(|(_, batch)| batch.num_rows()).sum();
    println!("{}\t{listed} of {rows} rows listed\t{sentences} sentences", arguments.output.display());
    Ok(())
}

fn main() -> Result<()> {
    let mut footprint = Footprint::start();
    let outcome = match Arguments::parse().verb {
        Verb::SpatialCaptions(arguments) => spatial_captions(&arguments, &mut footprint),
    };
    footprint.print()?;
    outcome
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mp4_box(kind: &[u8; 4], body: &[u8]) -> Vec<u8> {
        [&(body.len() as u32 + 8).to_be_bytes()[..], kind, body].concat()
    }

    fn words(words: &[u32]) -> Vec<u8> {
        words.iter().flat_map(|word| word.to_be_bytes()).collect()
    }

    /// A film of one track with this time scale and these words in its table of frames.
    fn film(timescale: u32, table: &[u32]) -> Vec<u8> {
        let table = mp4_box(b"stts", &words(table));
        let handler = mp4_box(b"hdlr", &[&words(&[0, 0])[..], b"vide"].concat());
        let header = mp4_box(b"mdhd", &words(&[0, 0, 0, timescale]));
        let information = mp4_box(b"minf", &mp4_box(b"stbl", &table));
        let media = mp4_box(b"mdia", &[handler, header, information].concat());
        // A box after the track, whose bytes a table cut short must not borrow
        [mp4_box(b"moov", &mp4_box(b"trak", &media)), mp4_box(b"free", &words(&[1; 8]))].concat()
    }

    #[test]
    fn a_clock_that_is_cut_short_or_zero_or_too_long_is_refused() {
        assert_eq!(frames_per_second(&film(25_000, &[0, 2, 30, 1000, 10, 2000])).unwrap(), 20.0);
        let refused = |timescale, table: &[u32]| frames_per_second(&film(timescale, table)).unwrap_err().to_string();
        assert!(refused(25_000, &[0, 3, 30, 1000, 10, 2000]).contains("ends before its 3 entries"));
        assert!(refused(25_000, &[0]).contains("cut short"));
        assert!(refused(0, &[0, 1, 30, 1000]).contains("timescale 0"));
        assert!(refused(1, &[0, 2, u32::MAX, u32::MAX, u32::MAX, u32::MAX]).contains("lasts too long"));
    }
}
