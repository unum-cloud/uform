//! Finds the rows of a dataset that public models place differently, that join many of its topics
//! and that hold the most to see, and lists them as the dataset's `core`.
//!
//! No text of a row is read, and the model in training takes no part: every score comes from
//! embeddings, boxes and masks that other models gave the media.
//!
//! `sample` writes the table of rows that the models are run on:
//!
//!     shard       string                 the shard's path under `--root`
//!     row         int64                  the row in the shard
//!     row_sha256  string                 the row's fingerprint, as every list names it
//!     item        fixed_size_binary[16]  the row's name
//!     media       string                 `picture`, `clip` or `recording`
//!     stored_width, stored_height      int32  the picture's size as the shard holds it
//!     original_width, original_height  int32  its size as its source named it
//!
//! `select` reads that table and the table of scores, which has `shard`, `row`, `whole`, `cluster`,
//! `topic`, `disagreement`, `bridge_bits`, `density_break`, `hub_count`, `tight_row_count`,
//! `near_test`, `nearest_test_similarity` and `duplicate`, and writes every row again with its
//! `core_score`, its `core_reason`, the guard that refused it or none, and whether it is selected.
//! `show` writes one page of those rows with their pictures.
//!
//! File: scripts/tools/mine_core_rows.rs
//! Author: Ash Vardanian
//! Date: December 30, 2026

use std::collections::HashMap;
use std::fmt::Write as _;
use std::fs::{self, File};
use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use anyhow::{Context, Result, ensure};
use arrow::array::{
    Array, ArrayRef, AsArray, BooleanArray, FixedSizeBinaryBuilder, Float32Array, Int32Array, Int32Builder,
    Int64Builder, RecordBatch, StringArray, StringBuilder,
};
use arrow::compute::concat_batches;
use arrow::datatypes::{DataType, Field, Float32Type, Int32Type, Int64Type, Schema, UInt32Type};
use base64::Engine as _;
use clap::{Args, Parser, Subcommand};
use corpus_tools::library::parquet_and_tar_shards;
use corpus_tools::library::row_keys_and_fingerprints::{self, FILMS, PICTURES};
use corpus_tools::library::worker_pools_and_footprint::Footprint;
use parquet::arrow::ProjectionMask;
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
use stringzilla as sz;
use turbojpeg::{Compressor, Decompressor, Image, PixelFormat, ScalingFactor, Subsamp};

const ROWS_IN_GROUP: usize = 1 << 16;
/// The size columns of a picture shard that `sample` copies: as stored, and as the source named it.
const SIZES: [&str; 4] = ["stored_width", "stored_height", "original_width", "original_height"];

#[derive(Parser)]
#[command(about = "Lists the rows of a dataset that public models place differently, as its core")]
struct Arguments {
    #[command(subcommand)]
    verb: Verb,
}

#[derive(Subcommand)]
enum Verb {
    /// Draws rows of training shards, the same for a seed, into a table of `shard`, `row`,
    /// `row_sha256`, `item` and `media`
    Sample(SampleArguments),
    /// Lists the rows that pass every guard, up to each dataset's quota and each topic's cap
    Select(SelectArguments),
    /// Writes one page of selected rows, rows drawn at random and rows a guard refused
    Show(ShowArguments),
}

#[derive(Args)]
struct SampleArguments {
    /// Globs of training shards under the root, as `cc12m/v4/train/*.parquet`
    #[arg(required = true)]
    shards: Vec<String>,
    /// A folder laid out like the bucket, which is only read
    #[arg(long)]
    root: PathBuf,
    /// Rows drawn over all datasets, each the first folder under the root: split by the square root
    /// of each dataset's rows, a dataset that holds fewer than its part giving all it has
    #[arg(long)]
    rows: usize,
    /// Another seed draws other shards, and a smaller count with the same seed a part of the same
    /// rows
    #[arg(long)]
    seed: u64,
    /// The table of drawn rows
    #[arg(long)]
    output: PathBuf,
}

#[derive(Args)]
struct SelectArguments {
    /// The table that `sample` wrote
    #[arg(long)]
    rows: PathBuf,
    /// The table of scores, one row for each sampled row
    #[arg(long)]
    scores: PathBuf,
    /// Globs of the tables of boxes that a detector found in each sampled row
    #[arg(long, required = true)]
    boxes: Vec<String>,
    /// Globs of the tables that hold `patch_rank`, how many distinct patches a self-supervised
    /// model sees in each row
    #[arg(long, required = true)]
    patches: Vec<String>,
    /// A folder laid out like the bucket, whose pictures are read for collage lines
    #[arg(long)]
    root: PathBuf,
    /// Workers that decode pictures
    #[arg(long, default_value_t = 32)]
    threads: usize,
    /// The rows of the core over all datasets, split by the square root of each dataset's rows
    #[arg(long)]
    core_rows: usize,
    /// The datasets that rows are selected from, as `cc12m wit`; every dataset of the sample where
    /// none is named
    #[arg(long, num_args = 1..)]
    datasets: Vec<String>,
    /// Every sampled row with its score, its reason, its refusal and whether it is selected
    #[arg(long)]
    output: PathBuf,
}

#[derive(Args)]
struct ShowArguments {
    /// The table that `select` wrote
    #[arg(long)]
    selection: PathBuf,
    /// A folder laid out like the bucket, which is only read
    #[arg(long)]
    root: PathBuf,
    /// Rows of each dataset in each part of the page
    #[arg(long, default_value_t = 20)]
    rows_in_dataset: usize,
    #[arg(long)]
    seed: u64,
    /// The page, one file that holds its pictures
    #[arg(long)]
    output: PathBuf,
}

/// What a row holds besides its texts, which decides how it is inspected.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Media {
    Picture,
    Clip,
    Recording,
}

impl Media {
    /// The kind of a shard by its columns, refusing a shard with none or with several.
    fn of(schema: &Schema) -> Result<Self> {
        let has = |name: &&str| schema.field_with_name(name).is_ok();
        let found = [
            (Media::Picture, has(&"tar_byte_offset") || PICTURES.iter().any(has)),
            (Media::Clip, FILMS.iter().any(has)),
            (Media::Recording, has(&"audio")),
        ];
        let mut kinds = found.iter().filter(|(_, held)| *held).map(|(media, _)| *media);
        let media = kinds.next().context("a shard holds no picture, clip or recording")?;
        ensure!(kinds.next().is_none(), "a shard holds media of several kinds");
        Ok(media)
    }

    fn name(self) -> &'static str {
        match self {
            Media::Picture => "picture",
            Media::Clip => "clip",
            Media::Recording => "recording",
        }
    }
}

/// The dataset of a shard, the first folder of its path under the root.
fn dataset_of<'path>(root: &Path, shard: &'path Path) -> Result<&'path str> {
    let name = shard.strip_prefix(root)?.iter().next().and_then(|name| name.to_str());
    name.context("the dataset has no name")
}

/// The builders of the table that `sample` writes, which every shard appends to.
struct SampledRows {
    shard: StringBuilder,
    row: Int64Builder,
    row_sha256: StringBuilder,
    item: FixedSizeBinaryBuilder,
    media: StringBuilder,
    /// The stored width and height, then the width and height that the source named.
    sizes: [Int32Builder; 4],
}

impl SampledRows {
    fn schema() -> Schema {
        Schema::new(vec![
            Field::new("shard", DataType::Utf8, false),
            Field::new("row", DataType::Int64, false),
            Field::new("row_sha256", DataType::Utf8, false),
            Field::new("item", DataType::FixedSizeBinary(16), false),
            Field::new("media", DataType::Utf8, false),
            Field::new(SIZES[0], DataType::Int32, false),
            Field::new(SIZES[1], DataType::Int32, false),
            Field::new(SIZES[2], DataType::Int32, false),
            Field::new(SIZES[3], DataType::Int32, false),
        ])
    }

    /// Appends the first `wanted` rows of a shard in the order of their hashes under the seed, or
    /// all of them, and returns how many it took.
    fn append(&mut self, root: &Path, shard: &Path, wanted: usize, seed: u64, rows: &mut Vec<usize>) -> Result<usize> {
        let builder = ParquetRecordBatchReaderBuilder::try_new(File::open(shard)?)?;
        let media = Media::of(builder.schema())?;
        ensure!(media == Media::Picture, "no inspection of {}s yet", media.name());
        let key = shard.strip_prefix(root)?.to_str().context("the shard's path is not UTF-8")?;
        let count = usize::try_from(builder.metadata().file_metadata().num_rows())?;
        rows.clear();
        rows.extend(0..count);
        if wanted < count {
            let rank = |&row: &usize| sz::hash(row.to_le_bytes(), sz::hash(key, seed));
            rows.select_nth_unstable_by_key(wanted, rank);
            rows.truncate(wanted);
            rows.sort_unstable();
        }
        let fingerprints = row_keys_and_fingerprints::fingerprint_rows(shard, rows)?;
        let mask = ProjectionMask::columns(builder.parquet_schema(), ["item"].into_iter().chain(SIZES));
        let (mut first_row, mut next) = (0, rows.iter().copied().peekable());
        for batch in builder.with_projection(mask).build()? {
            let batch = batch?;
            let items = column(&batch, "item")?.as_fixed_size_binary();
            let mut sizes = [None; 4];
            for (size, name) in sizes.iter_mut().zip(SIZES) {
                *size = Some(column(&batch, name)?.as_primitive::<Int32Type>());
            }
            while let Some(row) = next.next_if(|&row| row < first_row + batch.num_rows()) {
                let live = fingerprints.get(&row).with_context(|| format!("row {row} has no fingerprint"))?;
                self.shard.append_value(key);
                self.row.append_value(i64::try_from(row)?);
                self.row_sha256.append_value(&live.fingerprint);
                self.item.append_value(items.value(row - first_row))?;
                self.media.append_value(media.name());
                for (builder, size) in self.sizes.iter_mut().zip(sizes) {
                    builder.append_value(size.context("a size was not read")?.value(row - first_row));
                }
            }
            first_row += batch.num_rows();
        }
        Ok(rows.len())
    }

    fn finish(&mut self) -> Result<RecordBatch> {
        let columns: Vec<ArrayRef> = vec![
            Arc::new(self.shard.finish()),
            Arc::new(self.row.finish()),
            Arc::new(self.row_sha256.finish()),
            Arc::new(self.item.finish()),
            Arc::new(self.media.finish()),
            Arc::new(self.sizes[0].finish()),
            Arc::new(self.sizes[1].finish()),
            Arc::new(self.sizes[2].finish()),
            Arc::new(self.sizes[3].finish()),
        ];
        Ok(RecordBatch::try_new(Arc::new(Self::schema()), columns)?)
    }
}

/// Draws whole shards of each dataset in the order of their hashes under the seed, and of the last
/// one as many rows as still fit, so that the rows lie together and a smaller draw is a part of a
/// larger one.
fn sample(arguments: &SampleArguments, footprint: &mut Footprint) -> Result<()> {
    let mut shards = parquet_and_tar_shards::find_shards(&arguments.root, &arguments.shards)?;
    // The order goes by the path under the root, so the same shards are drawn wherever the root
    // lies.
    let order = |shard: &PathBuf| -> Result<(String, u64)> {
        let dataset = dataset_of(&arguments.root, shard)?.to_string();
        let key = shard.strip_prefix(&arguments.root)?.to_str().context("the shard's path is not UTF-8")?;
        ensure!(!key.contains("/test/"), "{key} is a test");
        Ok((dataset, sz::hash(key, arguments.seed)))
    };
    let mut ordered = Vec::with_capacity(shards.len());
    for shard in shards.drain(..) {
        ordered.push((order(&shard)?, shard));
    }
    ordered.sort_unstable();

    let mut sampled = SampledRows {
        shard: StringBuilder::new(),
        row: Int64Builder::new(),
        row_sha256: StringBuilder::new(),
        item: FixedSizeBinaryBuilder::new(16),
        media: StringBuilder::new(),
        sizes: std::array::from_fn(|_| Int32Builder::new()),
    };
    // Every dataset's rows by its footers, then its part of the draw.
    let datasets: Vec<&[((String, u64), PathBuf)]> =
        ordered.chunk_by(|((left, _), _), ((right, _), _)| left == right).collect();
    let mut rows_in_dataset = Vec::with_capacity(datasets.len());
    for shards in &datasets {
        let mut rows = 0;
        for (_, shard) in shards.iter() {
            let footer = ParquetRecordBatchReaderBuilder::try_new(File::open(shard)?)?;
            rows += usize::try_from(footer.metadata().file_metadata().num_rows())?;
        }
        rows_in_dataset.push(rows);
    }
    let mut quotas = Vec::new();
    dataset_quotas(&rows_in_dataset, arguments.rows, 1, &mut quotas);

    let mut rows = Vec::new();
    for ((shards, &quota), &held) in datasets.iter().zip(&quotas).zip(&rows_in_dataset) {
        let ((dataset, _), _) = &shards[0];
        let (mut taken, mut read) = (0, 0);
        for (_, shard) in shards.iter() {
            if taken == quota {
                break;
            }
            taken += sampled.append(&arguments.root, shard, quota - taken, arguments.seed, &mut rows)?;
            footprint.read += fs::metadata(shard)?.len();
            read += 1;
        }
        println!("{dataset}\t{taken} of {held} rows\t{read} shards");
    }
    let batch = sampled.finish()?;
    let mut writer = parquet_and_tar_shards::writer(File::create(&arguments.output)?, batch.schema(), ROWS_IN_GROUP)?;
    writer.write(&batch)?;
    writer.close()?;
    footprint.written += fs::metadata(&arguments.output)?.len();
    Ok(())
}

/// The scores of how models place a row, in the order of their columns, and the score of what it
/// holds.
const SCORES: [&str; 3] = ["disagreement", "bridge_bits", "density_break"];
const STRUCTURE: &str = "structure";
/// The counts of a row's boxes that the structure score is the mean percentile of.
const STRUCTURE_COUNTS: [&str; 4] =
    ["object_class_count", "same_class_pair_count", "overlapping_pair_count", "nested_pair_count"];
/// The other counts, which the table keeps for reading.
const OTHER_COUNTS: [&str; 2] = ["object_count", "small_object_count"];
/// A box counts from this score on, the detectors' own default for display.
const BOX_SCORE: f32 = 0.4;
/// A box under this share of the frame is small.
const SMALL_BOX_AREA: f32 = 0.01;
/// Two boxes overlap from this intersection over union on; below it they only touch.
const OVERLAP: f32 = 0.1;
/// A box is nested in another that holds this share of it.
const NESTED: f32 = 0.9;
/// A picture whose shorter stored side is below this many pixels holds too little.
const SHORTEST_SIDE: i32 = 160;
/// The brightness step, of 255, that makes an edge between two neighbouring pixels.
const COLLAGE_STEP: u8 = 24;
/// The longer side a picture is decoded to at least before its collage lines are counted.
const COLLAGE_SIDE: usize = 256;
/// The hundredths of a picture's height, at the top and at the bottom, where a line is no collage
/// line.
const COLLAGE_MARGIN: usize = 20;
/// No topic gives more than this many times its even share of a dataset's quota.
const TOPIC_CAP_FACTOR: usize = 2;
/// No dataset gives more than one in this many of its rows.
const QUOTA_ONE_IN: usize = 20;

/// Why a row cannot enter the core.
#[derive(Clone, Copy, PartialEq)]
enum Refusal {
    /// Another row shows the same media, by its name or by the model that tells duplicates.
    Duplicate,
    /// A frozen test holds media that a graph model places as near this row as its own neighbours.
    NearTest,
    /// The picture's shorter stored side is under `SHORTEST_SIDE` pixels.
    TooSmall,
    /// A straight edge crosses the whole picture, as between the pictures of a collage.
    Collage,
    /// The picture's shape is not the one its source named, as when a host answers with a
    /// placeholder.
    Misshapen,
    /// The index of a graph model found too few neighbours of the row.
    FewNeighbours,
    /// A score of the row is not a finite number.
    ScoreNotFinite,
    /// The row's dataset is not among those that rows are selected from.
    OtherDataset,
}

impl Refusal {
    fn name(self) -> &'static str {
        match self {
            Refusal::Duplicate => "duplicate",
            Refusal::NearTest => "near a test",
            Refusal::TooSmall => "too small",
            Refusal::Collage => "collage",
            Refusal::Misshapen => "misshapen",
            Refusal::FewNeighbours => "few neighbours",
            Refusal::ScoreNotFinite => "score not finite",
            Refusal::OtherDataset => "other dataset",
        }
    }
}

/// Whether a picture's width over its height differs by over 2% from what its source named, the
/// packer's own test for a placeholder; a source that named no size decides nothing.
fn is_misshapen(width: i32, height: i32, named_width: i32, named_height: i32) -> bool {
    if width <= 0 || height <= 0 || named_width <= 0 || named_height <= 0 {
        return false;
    }
    let (found, named) = (f64::from(width) / f64::from(height), f64::from(named_width) / f64::from(named_height));
    (found / named - 1.0).abs() > 0.02
}

/// Counts the rows of a picture that a straight edge crosses almost whole: where the brightness
/// steps by `COLLAGE_STEP` or more between the row and the next at nine in ten of their pixels.
/// The outer `COLLAGE_MARGIN` hundredths at the top and the bottom are left out, where a frame, a
/// letterbox bar or the caption strip of a stock photograph would count.
fn count_collage_rows(brightness: &[u8], width: usize) -> usize {
    if width == 0 {
        return 0;
    }
    let crossed_pixels = (width * 9).div_ceil(10);
    let is_crossed = |pair: &&[u8]| {
        let (upper, lower) = pair.split_at(width);
        let steps = upper.iter().zip(lower).filter(|(above, below)| above.abs_diff(**below) >= COLLAGE_STEP);
        steps.count() >= crossed_pixels
    };
    let pairs = brightness.len() / width - 1;
    let margin = (pairs * COLLAGE_MARGIN).div_ceil(100);
    let inner = brightness.windows(2 * width).step_by(width).skip(margin).take(pairs.saturating_sub(2 * margin));
    inner.filter(is_crossed).count()
}

/// What a worker reuses from picture to picture while it counts collage lines.
struct CollageScratch {
    decompressor: Decompressor,
    jpeg: Vec<u8>,
    brightness: Vec<u8>,
    turned: Vec<u8>,
}

/// Counts the collage lines of one JPEG: the crossed rows of the picture and of its transpose.
fn count_collage_lines(scratch: &mut CollageScratch) -> Result<usize> {
    let CollageScratch { decompressor, jpeg, brightness, turned } = scratch;
    let header = decompressor.read_header(jpeg)?;
    let longer = header.width.max(header.height);
    let factor = [ScalingFactor::ONE_EIGHTH, ScalingFactor::ONE_QUARTER, ScalingFactor::ONE_HALF]
        .into_iter()
        .find(|factor| factor.scale(longer) >= COLLAGE_SIDE)
        .unwrap_or(ScalingFactor::ONE);
    decompressor.set_scaling_factor(factor)?;
    let (width, height) = (factor.scale(header.width), factor.scale(header.height));
    brightness.resize(width * height, 0);
    let image = Image { pixels: brightness.as_mut_slice(), width, pitch: width, height, format: PixelFormat::GRAY };
    decompressor.decompress(jpeg, image)?;
    turned.resize(width * height, 0);
    for (row, pixels) in brightness.chunks_exact(width).enumerate() {
        for (column, &pixel) in pixels.iter().enumerate() {
            turned[column * height + row] = pixel;
        }
    }
    Ok(count_collage_rows(brightness, width) + count_collage_rows(turned, height))
}

/// Where the pictures of a shard lie in its tar, by row.
fn read_tar_ranges(shard: &Path) -> Result<Vec<(u64, usize)>> {
    let builder = ParquetRecordBatchReaderBuilder::try_new(File::open(shard)?)?;
    let mask = ProjectionMask::columns(builder.parquet_schema(), ["tar_byte_offset", "tar_byte_length"]);
    let mut ranges = Vec::new();
    for batch in builder.with_projection(mask).build()? {
        let batch = batch?;
        let offsets = column(&batch, "tar_byte_offset")?.as_primitive::<Int64Type>();
        let lengths = column(&batch, "tar_byte_length")?.as_primitive::<Int64Type>();
        for (&offset, &length) in offsets.values().iter().zip(lengths.values()) {
            ranges.push((u64::try_from(offset)?, usize::try_from(length)?));
        }
    }
    Ok(ranges)
}

/// Counts the collage lines of every sampled picture, the rows split over the workers; a picture
/// that is no JPEG, or that the decoder refuses, counts none.
fn read_collage_lines(
    root: &Path,
    shards: &StringArray,
    rows: &[i64],
    threads: usize,
    lines: &mut [u16],
) -> Result<()> {
    let mut ranges = HashMap::<&str, Vec<(u64, usize)>>::new();
    for shard in shards.iter().flatten() {
        if !ranges.contains_key(shard) {
            ranges.insert(shard, read_tar_ranges(&root.join(shard))?);
        }
    }
    let rows_in_part = lines.len().div_ceil(threads.max(1)).max(1);
    let ranges = &ranges;
    std::thread::scope(|scope| {
        let workers: Vec<_> = lines
            .chunks_mut(rows_in_part)
            .zip((0..).step_by(rows_in_part))
            .map(|(lines, first_row)| {
                scope.spawn(move || -> Result<()> {
                    let mut scratch = CollageScratch {
                        decompressor: Decompressor::new()?,
                        jpeg: Vec::new(),
                        brightness: Vec::new(),
                        turned: Vec::new(),
                    };
                    let mut opened: Option<(&str, File)> = None;
                    for (row, lines) in (first_row..).zip(lines) {
                        let shard = shards.value(row);
                        if opened.as_ref().is_none_or(|(held, _)| *held != shard) {
                            opened = Some((shard, File::open(root.join(shard).with_extension("tar"))?));
                        }
                        let (offset, length) = ranges[shard][usize::try_from(rows[row])?];
                        scratch.jpeg.resize(length, 0);
                        opened.as_ref().context("no tar is open")?.1.read_exact_at(&mut scratch.jpeg, offset)?;
                        *lines = match count_collage_lines(&mut scratch) {
                            Ok(count) => count.min(usize::from(u16::MAX)) as u16,
                            Err(_) => {
                                scratch.decompressor = Decompressor::new()?;
                                0
                            }
                        };
                    }
                    Ok(())
                })
            })
            .collect();
        workers.into_iter().try_for_each(|worker| worker.join().expect("a worker of the collage lines panicked"))
    })
}

/// Reads one float column of tables that name rows by `shard` and `row`, by the row's place in the
/// sample.
fn read_float_column(
    globs: &[String],
    name: &str,
    place_of_row: &HashMap<(&str, i64), u32>,
    values: &mut [f32],
) -> Result<usize> {
    let mut read = 0;
    for pattern in globs {
        for path in glob::glob(pattern)? {
            for batch in ParquetRecordBatchReaderBuilder::try_new(File::open(path?)?)?.build()? {
                let batch = batch?;
                let shards = column(&batch, "shard")?.as_string::<i32>();
                let rows = column(&batch, "row")?.as_primitive::<Int64Type>();
                let column = column(&batch, name)?.as_primitive::<Float32Type>();
                for at in 0..batch.num_rows() {
                    if let Some(&place) = place_of_row.get(&(shards.value(at), rows.value(at))) {
                        values[place as usize] = column.value(at);
                        read += 1;
                    }
                }
            }
        }
    }
    Ok(read)
}

/// What the boxes of one picture hold, in the order of `STRUCTURE_COUNTS` and then `OTHER_COUNTS`.
type BoxCounts = [i32; STRUCTURE_COUNTS.len() + OTHER_COUNTS.len()];

/// Counts the boxes of one picture that score `BOX_SCORE` or more: their classes, the pairs of one
/// class, the pairs that overlap, the pairs of which one lies in the other, all of them, and the
/// small ones.
fn count_boxes(boxes: &[[f32; 4]], classes: &[i32], scores: &[f32], seen_classes: &mut Vec<i32>) -> BoxCounts {
    let area = |[left, top, right, bottom]: [f32; 4]| (right - left).max(0.0) * (bottom - top).max(0.0);
    let shared = |first: [f32; 4], second: [f32; 4]| {
        area([first[0].max(second[0]), first[1].max(second[1]), first[2].min(second[2]), first[3].min(second[3])])
    };
    let is_kept = |at: &usize| scores[*at] >= BOX_SCORE;
    let (mut objects, mut small, mut same_class, mut overlapping, mut nested) = (0, 0, 0, 0, 0);
    seen_classes.clear();
    for first in (0..boxes.len()).filter(is_kept) {
        objects += 1;
        small += i32::from(area(boxes[first]) < SMALL_BOX_AREA);
        if !seen_classes.contains(&classes[first]) {
            seen_classes.push(classes[first]);
        }
        for second in (first + 1..boxes.len()).filter(is_kept) {
            let (in_both, smaller) = (shared(boxes[first], boxes[second]), area(boxes[first]).min(area(boxes[second])));
            let in_either = area(boxes[first]) + area(boxes[second]) - in_both;
            same_class += i32::from(classes[first] == classes[second]);
            overlapping += i32::from(in_either > 0.0 && in_both / in_either > OVERLAP);
            nested += i32::from(smaller > 0.0 && in_both / smaller >= NESTED);
        }
    }
    [seen_classes.len() as i32, same_class, overlapping, nested, objects, small]
}

/// Reads the counts of every sampled row's boxes from the tables of a detector, by the row's place
/// in the sample.
fn read_box_counts(
    globs: &[String],
    place_of_row: &HashMap<(&str, i64), u32>,
    counts: &mut [BoxCounts],
) -> Result<usize> {
    let (mut seen_classes, mut corners, mut counted) = (Vec::new(), Vec::new(), 0);
    for pattern in globs {
        for path in glob::glob(pattern)? {
            for batch in ParquetRecordBatchReaderBuilder::try_new(File::open(path?)?)?.build()? {
                let batch = batch?;
                let shards = column(&batch, "shard")?.as_string::<i32>();
                let rows = column(&batch, "row")?.as_primitive::<Int64Type>();
                let [boxes, classes, scores] =
                    ["boxes", "classes", "scores"].map(|name| column(&batch, name).map(|lists| lists.as_list::<i32>()));
                let (boxes, classes, scores) = (boxes?, classes?, scores?);
                for at in 0..batch.num_rows() {
                    let Some(&place) = place_of_row.get(&(shards.value(at), rows.value(at))) else { continue };
                    let (row_boxes, row_classes, row_scores) = (boxes.value(at), classes.value(at), scores.value(at));
                    let values = row_boxes.as_fixed_size_list().values().as_primitive::<Float32Type>().values();
                    corners.clear();
                    corners.extend_from_slice(values.as_chunks::<4>().0);
                    let classes = row_classes.as_primitive::<Int32Type>().values();
                    let scores = row_scores.as_primitive::<Float32Type>().values();
                    counts[place as usize] = count_boxes(&corners, classes, scores, &mut seen_classes);
                    counted += 1;
                }
            }
        }
    }
    Ok(counted)
}

/// Reads a whole table of a few hundred thousand rows as one batch.
fn read_table(path: &Path) -> Result<RecordBatch> {
    let reader = ParquetRecordBatchReaderBuilder::try_new(File::open(path)?)?.build()?;
    let batches = reader.collect::<std::result::Result<Vec<_>, _>>()?;
    let schema = batches.first().with_context(|| format!("{} is empty", path.display()))?.schema();
    Ok(concat_batches(&schema, &batches)?)
}

fn column<'table>(table: &'table RecordBatch, name: &str) -> Result<&'table ArrayRef> {
    table.column_by_name(name).with_context(|| format!("no column {name}"))
}

/// Splits `wanted` rows over datasets by the square root of their rows, none past one in
/// `one_in` of its own; what a capped dataset cannot take goes to the others, in one pass in the
/// order of cap over weight.
fn dataset_quotas(rows_in_dataset: &[usize], wanted: usize, one_in: usize, quotas: &mut Vec<usize>) {
    let weight = |rows: usize| (rows as f64).sqrt();
    let cap = |rows: usize| rows / one_in;
    let mut order: Vec<usize> = (0..rows_in_dataset.len()).collect();
    let tightness = |&dataset: &usize| cap(rows_in_dataset[dataset]) as f64 / weight(rows_in_dataset[dataset]).max(1.0);
    order.sort_unstable_by(|left, right| tightness(left).total_cmp(&tightness(right)));
    let mut weight_left: f64 = rows_in_dataset.iter().map(|&rows| weight(rows)).sum();
    let mut rows_left = wanted as f64;
    quotas.clear();
    quotas.resize(rows_in_dataset.len(), 0);
    for dataset in order {
        let rows = rows_in_dataset[dataset];
        let share = if weight_left > 0.0 { rows_left * weight(rows) / weight_left } else { 0.0 };
        quotas[dataset] = (share.round() as usize).min(cap(rows));
        rows_left -= quotas[dataset] as f64;
        weight_left -= weight(rows);
    }
}

/// Writes each row's percentile among the rows of its dataset that no guard refused, for one score.
fn percentiles_in_datasets(
    scores: &[f32],
    dataset_of_row: &[u32],
    is_refused: &[bool],
    order: &mut Vec<u32>,
    percentiles: &mut [f32],
) {
    order.clear();
    order.extend((0..scores.len() as u32).filter(|&row| !is_refused[row as usize]));
    order.sort_unstable_by(|&left, &right| {
        let by_dataset = dataset_of_row[left as usize].cmp(&dataset_of_row[right as usize]);
        by_dataset.then(scores[left as usize].total_cmp(&scores[right as usize])).then(left.cmp(&right))
    });
    for rows in order.chunk_by(|&left, &right| dataset_of_row[left as usize] == dataset_of_row[right as usize]) {
        for (rank, &row) in rows.iter().enumerate() {
            percentiles[row as usize] = rank as f32 / rows.len().max(2).saturating_sub(1) as f32;
        }
    }
}

fn select(arguments: &SelectArguments, footprint: &mut Footprint) -> Result<()> {
    let (sampled, scored) = (read_table(&arguments.rows)?, read_table(&arguments.scores)?);
    footprint.read += fs::metadata(&arguments.rows)?.len() + fs::metadata(&arguments.scores)?.len();
    let count = sampled.num_rows();
    ensure!(scored.num_rows() == count, "the scores hold {} rows and the sample {count}", scored.num_rows());
    let shards = column(&sampled, "shard")?.as_string::<i32>();
    let rows = column(&sampled, "row")?.as_primitive::<Int64Type>();
    ensure!(column(&scored, "shard")?.as_string::<i32>() == shards, "the scores list other shards than the sample");
    ensure!(column(&scored, "row")?.as_primitive::<Int64Type>() == rows, "the scores list other rows than the sample");
    let items = column(&sampled, "item")?.as_fixed_size_binary();
    let whole = column(&scored, "whole")?.as_boolean();
    let (near_tests, duplicates) =
        (column(&scored, "near_test")?.as_boolean(), column(&scored, "duplicate")?.as_boolean());
    let topics = column(&scored, "topic")?.as_primitive::<UInt32Type>().values();
    let mut score_columns = Vec::with_capacity(SCORES.len());
    for name in SCORES {
        score_columns.push(column(&scored, name)?.as_primitive::<Float32Type>().values());
    }

    let (mut dataset_numbers, mut datasets) = (HashMap::<&str, u32>::new(), Vec::<&str>::new());
    let mut dataset_of_row = Vec::with_capacity(count);
    for shard in shards.iter().flatten() {
        let (dataset, _) = shard.split_once('/').context("a shard lies under no dataset")?;
        let number = *dataset_numbers.entry(dataset).or_insert_with(|| {
            datasets.push(dataset);
            datasets.len() as u32 - 1
        });
        dataset_of_row.push(number);
    }

    let mut place_of_row = HashMap::<(&str, i64), u32>::with_capacity(count);
    for row in 0..count {
        place_of_row.insert((shards.value(row), rows.value(row)), row as u32);
    }
    let mut box_counts = vec![BoxCounts::default(); count];
    let counted = read_box_counts(&arguments.boxes, &place_of_row, &mut box_counts)?;
    ensure!(counted == count, "the tables of boxes hold {counted} of the {count} sampled rows");
    let mut patch_ranks = vec![0f32; count];
    let ranked = read_float_column(&arguments.patches, "patch_rank", &place_of_row, &mut patch_ranks)?;
    ensure!(ranked == count, "the tables of patches hold {ranked} of the {count} sampled rows");
    let mut collage_lines = vec![0u16; count];
    read_collage_lines(&arguments.root, shards, rows.values(), arguments.threads, &mut collage_lines)?;
    let widths = column(&sampled, "stored_width")?.as_primitive::<Int32Type>().values();
    let heights = column(&sampled, "stored_height")?.as_primitive::<Int32Type>().values();
    let named_widths = column(&sampled, "original_width")?.as_primitive::<Int32Type>().values();
    let named_heights = column(&sampled, "original_height")?.as_primitive::<Int32Type>().values();

    let mut refusals: Vec<Option<Refusal>> = Vec::with_capacity(count);
    let mut first_of_item = HashMap::<&[u8], u32>::with_capacity(count);
    for row in 0..count {
        let finite = score_columns.iter().all(|scores| scores[row].is_finite());
        let is_asked_for = arguments.datasets.is_empty()
            || arguments.datasets.iter().any(|dataset| dataset == datasets[dataset_of_row[row] as usize]);
        let refusal = if !is_asked_for {
            Some(Refusal::OtherDataset)
        } else if first_of_item.insert(items.value(row), row as u32).is_some() || duplicates.value(row) {
            Some(Refusal::Duplicate)
        } else if near_tests.value(row) {
            Some(Refusal::NearTest)
        } else if widths[row].min(heights[row]) < SHORTEST_SIDE {
            Some(Refusal::TooSmall)
        } else if is_misshapen(widths[row], heights[row], named_widths[row], named_heights[row]) {
            Some(Refusal::Misshapen)
        } else if collage_lines[row] > 0 {
            Some(Refusal::Collage)
        } else if !whole.value(row) {
            Some(Refusal::FewNeighbours)
        } else if !finite {
            Some(Refusal::ScoreNotFinite)
        } else {
            None
        };
        refusals.push(refusal);
    }
    let is_refused: Vec<bool> = refusals.iter().map(Option::is_some).collect();

    let (mut order, mut percentiles) = (Vec::with_capacity(count), vec![0f32; count]);
    let (mut placing, mut highest) = (vec![0f32; count], vec![(f32::NEG_INFINITY, 0u8); count]);
    for (score, scores) in score_columns.iter().enumerate() {
        percentiles_in_datasets(scores, &dataset_of_row, &is_refused, &mut order, &mut percentiles);
        for row in order.iter().map(|&row| row as usize) {
            placing[row] += percentiles[row] / SCORES.len() as f32;
            if percentiles[row] > highest[row].0 {
                highest[row] = (percentiles[row], score as u8);
            }
        }
    }
    let (mut structure, mut one_count) = (vec![0f32; count], vec![0f32; count]);
    for at in 0..STRUCTURE_COUNTS.len() {
        for (count, counts) in one_count.iter_mut().zip(&box_counts) {
            *count = counts[at] as f32;
        }
        percentiles_in_datasets(&one_count, &dataset_of_row, &is_refused, &mut order, &mut percentiles);
        for row in order.iter().map(|&row| row as usize) {
            structure[row] += percentiles[row] / STRUCTURE_COUNTS.len() as f32;
        }
    }
    // A picture holds much by what the detector can name or by how many distinct patches a model
    // sees in it, whichever says more, so that a map, a drawing or a page of writing holds
    // something too.
    percentiles_in_datasets(&patch_ranks, &dataset_of_row, &is_refused, &mut order, &mut percentiles);
    for row in order.iter().map(|&row| row as usize) {
        structure[row] = structure[row].max(percentiles[row]);
    }
    // A row must both hold much and be placed differently: the geometric mean is low when either
    // is.
    let core_scores: Vec<f32> =
        placing.iter().zip(&structure).map(|(placing, structure)| (placing * structure).sqrt()).collect();

    // A dataset that rows are not selected from counts no row, so it gets no quota.
    let mut rows_in_dataset = vec![0usize; datasets.len()];
    for (&dataset, refusal) in dataset_of_row.iter().zip(&refusals) {
        rows_in_dataset[dataset as usize] += usize::from(*refusal != Some(Refusal::OtherDataset));
    }
    let mut quotas = Vec::new();
    dataset_quotas(&rows_in_dataset, arguments.core_rows, QUOTA_ONE_IN, &mut quotas);
    let topic_count = topics.iter().max().map_or(0, |&topic| topic as usize + 1);
    let (mut taken_in_topic, mut is_selected) = (vec![0usize; topic_count], vec![false; count]);
    order.clear();
    order.extend((0..count as u32).filter(|&row| !is_refused[row as usize]));
    order.sort_unstable_by(|&left, &right| {
        let by_dataset = dataset_of_row[left as usize].cmp(&dataset_of_row[right as usize]);
        by_dataset.then(core_scores[right as usize].total_cmp(&core_scores[left as usize])).then(left.cmp(&right))
    });
    for candidates in order.chunk_by(|&left, &right| dataset_of_row[left as usize] == dataset_of_row[right as usize]) {
        let dataset = dataset_of_row[candidates[0] as usize] as usize;
        taken_in_topic.fill(0);
        for &row in candidates {
            taken_in_topic[topics[row as usize] as usize] = 1;
        }
        let occupied_topics: usize = taken_in_topic.iter().sum();
        let topic_cap = (TOPIC_CAP_FACTOR * quotas[dataset]).div_ceil(occupied_topics.max(1));
        taken_in_topic.fill(0);
        let mut taken = 0;
        for &row in candidates {
            let taken_here = &mut taken_in_topic[topics[row as usize] as usize];
            if taken < quotas[dataset] && *taken_here < topic_cap {
                *taken_here += 1;
                taken += 1;
                is_selected[row as usize] = true;
            }
        }
        let refused = rows_in_dataset[dataset] - candidates.len();
        println!(
            "{}\t{} rows\t{refused} refused\tquota {}\t{taken} selected\t{occupied_topics} topics, at most {topic_cap} rows of one",
            datasets[dataset], rows_in_dataset[dataset], quotas[dataset]
        );
    }

    let reasons: StringArray =
        (0..count).map(|row| (!is_refused[row]).then(|| SCORES[usize::from(highest[row].1)])).collect();
    let refused: StringArray = refusals.iter().map(|refusal| refusal.map(Refusal::name)).collect();
    let mut fields: Vec<Field> = sampled.schema().fields().iter().map(|field| field.as_ref().clone()).collect();
    let mut columns: Vec<ArrayRef> = sampled.columns().to_vec();
    fields.push(Field::new("core_score", DataType::Float32, false));
    columns.push(Arc::new(Float32Array::from(core_scores)));
    fields.push(Field::new("core_reason", DataType::Utf8, true));
    columns.push(Arc::new(reasons));
    fields.push(Field::new("refusal", DataType::Utf8, true));
    columns.push(Arc::new(refused));
    fields.push(Field::new("selected", DataType::Boolean, false));
    columns.push(Arc::new(BooleanArray::from(is_selected)));

    for name in
        SCORES.into_iter().chain(["hub_count", "tight_row_count", "cluster", "topic", "nearest_test_similarity"])
    {
        let (at, field) =
            scored.schema().column_with_name(name).map(|(at, field)| (at, field.clone())).context("no score")?;
        fields.push(field);
        columns.push(scored.column(at).clone());
    }
    fields.push(Field::new(STRUCTURE, DataType::Float32, false));
    columns.push(Arc::new(Float32Array::from(structure)));
    fields.push(Field::new("patch_rank", DataType::Float32, false));
    columns.push(Arc::new(Float32Array::from(patch_ranks)));
    fields.push(Field::new("collage_line_count", DataType::Int32, false));
    columns.push(Arc::new(collage_lines.iter().map(|&lines| i32::from(lines)).collect::<Int32Array>()));
    for (at, name) in STRUCTURE_COUNTS.into_iter().chain(OTHER_COUNTS).enumerate() {
        fields.push(Field::new(name, DataType::Int32, false));
        columns.push(Arc::new(box_counts.iter().map(|counts| counts[at]).collect::<Int32Array>()));
    }
    let schema = Arc::new(Schema::new(fields));
    let mut writer = parquet_and_tar_shards::writer(File::create(&arguments.output)?, schema.clone(), ROWS_IN_GROUP)?;
    writer.write(&RecordBatch::try_new(schema, columns)?)?;
    writer.close()?;
    footprint.written += fs::metadata(&arguments.output)?.len();
    Ok(())
}

/// The captions that the page prints under a picture, the first that a shard has.
const CAPTION_COLUMNS: [&str; 3] = ["original_caption_english", "qwen35_caption_english", "qwen3vl8b_caption_english"];
/// The longest caption the page prints, in bytes.
const CAPTION_BYTES: usize = 240;

/// One picture of the page: where it lies, and what is printed under it.
struct Shown {
    row: u32,
    note: String,
}

/// Where a picture's bytes lie in the tar of its shard, and its first caption.
struct Place {
    offset: u64,
    length: usize,
    caption: String,
}

/// Reads the places and captions of the listed rows of one shard.
fn read_places(shard: &Path, rows: &[usize], places: &mut HashMap<(PathBuf, usize), Place>) -> Result<()> {
    let builder = ParquetRecordBatchReaderBuilder::try_new(File::open(shard)?)?;
    let caption = CAPTION_COLUMNS.into_iter().find(|name| builder.schema().field_with_name(name).is_ok());
    let names = ["tar_byte_offset", "tar_byte_length"].into_iter().chain(caption);
    let mask = ProjectionMask::columns(builder.parquet_schema(), names);
    let (mut first_row, mut next) = (0, rows.iter().copied().peekable());
    for batch in builder.with_projection(mask).build()? {
        let batch = batch?;
        let offsets = column(&batch, "tar_byte_offset")?.as_primitive::<Int64Type>();
        let lengths = column(&batch, "tar_byte_length")?.as_primitive::<Int64Type>();
        let captions = caption.map(|name| column(&batch, name)).transpose()?.map(|captions| captions.as_list::<i32>());
        while let Some(row) = next.next_if(|&row| row < first_row + batch.num_rows()) {
            let at = row - first_row;
            let texts = captions.map(|captions| captions.value(at));
            let text = texts.as_ref().map(|texts| texts.as_string::<i32>()).filter(|texts| !texts.is_empty());
            let mut caption = text.map_or("", |texts| texts.value(0)).to_string();
            if caption.len() > CAPTION_BYTES {
                caption.truncate(caption.floor_char_boundary(CAPTION_BYTES));
                caption.push('…');
            }
            let place = Place {
                offset: u64::try_from(offsets.value(at))?,
                length: usize::try_from(lengths.value(at))?,
                caption,
            };
            places.insert((shard.to_path_buf(), row), place);
        }
        first_row += batch.num_rows();
    }
    Ok(())
}

/// The longer side that a picture of the page keeps at least, where it has it.
const SHOWN_SIDE: usize = 300;
const SHOWN_QUALITY: i32 = 80;

/// What `shrink` reuses from picture to picture.
struct ShrinkScratch {
    decompressor: Decompressor,
    compressor: Compressor,
    pixels: Vec<u8>,
}

/// Encodes a JPEG again at the smallest of the decoder's own scales that keeps `SHOWN_SIDE`, into
/// `smaller`.
fn shrink(jpeg: &[u8], scratch: &mut ShrinkScratch, smaller: &mut Vec<u8>) -> Result<()> {
    let header = scratch.decompressor.read_header(jpeg)?;
    let longer = header.width.max(header.height);
    let factor = [ScalingFactor::ONE_EIGHTH, ScalingFactor::ONE_QUARTER, ScalingFactor::ONE_HALF]
        .into_iter()
        .find(|factor| factor.scale(longer) >= SHOWN_SIDE)
        .unwrap_or(ScalingFactor::ONE);
    scratch.decompressor.set_scaling_factor(factor)?;
    let (width, height) = (factor.scale(header.width), factor.scale(header.height));
    scratch.pixels.resize(width * height * 3, 0);
    let decoded =
        Image { pixels: scratch.pixels.as_mut_slice(), width, pitch: width * 3, height, format: PixelFormat::RGB };
    scratch.decompressor.decompress(jpeg, decoded)?;
    let image = Image { pixels: scratch.pixels.as_slice(), width, pitch: width * 3, height, format: PixelFormat::RGB };
    *smaller = scratch.compressor.compress_to_vec(image)?;
    Ok(())
}

fn show(arguments: &ShowArguments, footprint: &mut Footprint) -> Result<()> {
    let selection = read_table(&arguments.selection)?;
    let count = selection.num_rows();
    let shards = column(&selection, "shard")?.as_string::<i32>();
    let rows = column(&selection, "row")?.as_primitive::<Int64Type>();
    let core_scores = column(&selection, "core_score")?.as_primitive::<Float32Type>().values();
    let reasons = column(&selection, "core_reason")?.as_string::<i32>();
    let refusals = column(&selection, "refusal")?.as_string::<i32>();
    let dataset_of = |row: u32| shards.value(row as usize).split_once('/').map_or("", |(dataset, _)| dataset);
    let mut score_columns = Vec::with_capacity(SCORES.len());
    for name in SCORES {
        score_columns.push(column(&selection, name)?.as_primitive::<Float32Type>().values());
    }
    let structure = column(&selection, STRUCTURE)?.as_primitive::<Float32Type>().values();
    let object_counts = column(&selection, "object_count")?.as_primitive::<Int32Type>().values();
    let class_counts = column(&selection, "object_class_count")?.as_primitive::<Int32Type>().values();
    let scores_of = |row: u32| {
        let at = row as usize;
        let mut note =
            format!("structure {:.2}, {} things of {} kinds; ", structure[at], object_counts[at], class_counts[at]);
        for (name, scores) in SCORES.iter().zip(&score_columns) {
            write!(note, "{name} {:.2} ", scores[at]).ok();
        }
        note
    };

    let eligible: Vec<u32> = (0..count as u32).filter(|&row| refusals.is_null(row as usize)).collect();
    let mut parts: Vec<(String, Vec<Shown>)> = Vec::new();
    let by_dataset = |order: &[u32], note: &dyn Fn(u32) -> String| {
        let mut taken = HashMap::<&str, usize>::new();
        let mut shown = Vec::new();
        for &row in order {
            let taken = taken.entry(dataset_of(row)).or_default();
            if *taken < arguments.rows_in_dataset {
                *taken += 1;
                shown.push(Shown { row, note: note(row) });
            }
        }
        shown.sort_by_key(|shown| dataset_of(shown.row));
        shown
    };
    let mut order = eligible.clone();
    order.sort_unstable_by(|&left, &right| {
        core_scores[right as usize].total_cmp(&core_scores[left as usize]).then(left.cmp(&right))
    });
    let with_reason = |row: u32| {
        format!("core {:.3}, by {}; {}", core_scores[row as usize], reasons.value(row as usize), scores_of(row))
    };
    parts.push(("Highest core score".to_string(), by_dataset(&order, &with_reason)));
    order.sort_unstable_by_key(|&row| sz::hash(row.to_le_bytes(), arguments.seed));
    parts.push((
        "Drawn at random from the rows that passed the same guards".to_string(),
        by_dataset(&order, &with_reason),
    ));
    for (name, scores) in SCORES.iter().zip(&score_columns).chain([(&STRUCTURE, &structure)]) {
        order.sort_unstable_by(|&left, &right| {
            scores[right as usize].total_cmp(&scores[left as usize]).then(left.cmp(&right))
        });
        let shown = order
            .iter()
            .take(arguments.rows_in_dataset.max(25))
            .map(|&row| Shown { row, note: scores_of(row) })
            .collect();
        parts.push((format!("Highest {name}"), shown));
    }
    let mut refused: Vec<u32> = (0..count as u32).filter(|&row| refusals.is_valid(row as usize)).collect();
    refused.sort_unstable_by_key(|&row| sz::hash(row.to_le_bytes(), arguments.seed));
    let refused_note = |row: u32| format!("refused: {}", refusals.value(row as usize));
    parts.push(("Refused by a guard".to_string(), by_dataset(&refused, &refused_note)));

    // Every row the page shows, by shard, so that each shard is opened once.
    let mut wanted = HashMap::<&str, Vec<usize>>::new();
    for shown in parts.iter().flat_map(|(_, shown)| shown) {
        wanted
            .entry(shards.value(shown.row as usize))
            .or_default()
            .push(usize::try_from(rows.value(shown.row as usize))?);
    }
    let mut places = HashMap::new();
    for (shard, rows) in &mut wanted {
        rows.sort_unstable();
        rows.dedup();
        read_places(&arguments.root.join(shard), rows, &mut places)?;
    }

    let (mut picture, mut smaller) = (Vec::new(), Vec::new());
    let mut scratch =
        ShrinkScratch { decompressor: Decompressor::new()?, compressor: Compressor::new()?, pixels: Vec::new() };
    scratch.compressor.set_quality(SHOWN_QUALITY)?;
    scratch.compressor.set_subsamp(Subsamp::Sub2x2)?;
    let mut page = String::from(
        "<!DOCTYPE html><meta charset=\"utf-8\"><title>Core rows</title><style>\
         body{font:14px sans-serif;margin:16px}h2{margin-top:32px}\
         .picture-row{display:flex;flex-wrap:wrap;gap:12px}\
         .picture-card{width:300px}.picture-card img{max-width:300px;max-height:300px}\
         .picture-note{color:#555;font-size:12px}</style>\n\
         <p>A row is selected for how much it holds and for how differently public models place it, \
         by its percentile in each among the rows of its own dataset.</p>\n",
    );
    let mut write_picture = |page: &mut String, row: u32| -> Result<String> {
        let shard = arguments.root.join(shards.value(row as usize));
        let place = places
            .get(&(shard.clone(), usize::try_from(rows.value(row as usize))?))
            .context("a shown row has no place")?;
        picture.resize(place.length, 0);
        File::open(shard.with_extension("tar"))?.read_exact_at(&mut picture, place.offset)?;
        // A picture that is no JPEG, or one the decoder refuses, is shown as it is stored.
        let shown = match shrink(&picture, &mut scratch, &mut smaller) {
            Ok(()) => &smaller,
            Err(_) => {
                scratch.decompressor = Decompressor::new()?;
                &picture
            }
        };
        page.push_str("<img src=\"data:image/jpeg;base64,");
        base64::engine::general_purpose::STANDARD.encode_string(shown, page);
        page.push_str("\">");
        Ok(html_escape::encode_text(&place.caption).into_owned())
    };
    for (title, shown) in &parts {
        writeln!(page, "<h2>{} ({})</h2><div class=\"picture-row\">", html_escape::encode_text(title), shown.len())?;
        for shown in shown {
            page.push_str("<div class=\"picture-card\">");
            let caption = write_picture(&mut page, shown.row)?;
            write!(
                page,
                "<div><b>{}</b> {caption}</div><div class=\"picture-note\">{}</div>",
                dataset_of(shown.row),
                shown.note
            )?;
            page.push_str("</div>\n");
        }
        page.push_str("</div>\n");
    }
    fs::write(&arguments.output, &page)?;
    footprint.written += page.len() as u64;
    let pictures: usize = parts.iter().map(|(_, shown)| shown.len()).sum();
    println!("{}\t{pictures} pictures in {} parts", arguments.output.display(), parts.len());
    Ok(())
}

fn main() -> Result<()> {
    let mut footprint = Footprint::start();
    let outcome = match Arguments::parse().verb {
        Verb::Sample(arguments) => sample(&arguments, &mut footprint),
        Verb::Select(arguments) => select(&arguments, &mut footprint),
        Verb::Show(arguments) => show(&arguments, &mut footprint),
    };
    footprint.print()?;
    outcome
}

#[cfg(test)]
mod tests {
    use super::*;

    fn schema_of(names: &[&str]) -> Schema {
        Schema::new(names.iter().map(|name| Field::new(*name, DataType::Binary, true)).collect::<Vec<_>>())
    }

    #[test]
    fn a_line_across_the_middle_is_a_collage_line_and_a_frame_or_a_ramp_is_none() {
        let (width, height) = (40, 100);
        let mut picture = vec![50u8; width * height];
        picture[width * 50..].fill(200);
        assert_eq!(count_collage_rows(&picture, width), 1);
        // The same step a tenth from the top is a frame or a caption strip.
        let mut framed = vec![200u8; width * height];
        framed[..width * 10].fill(50);
        assert_eq!(count_collage_rows(&framed, width), 0);
        let ramp: Vec<u8> = (0..width * height).map(|at| (at / width * 2) as u8).collect();
        assert_eq!(count_collage_rows(&ramp, width), 0);
        assert_eq!(count_collage_rows(&[], 0), 0);
    }

    #[test]
    fn a_picture_of_another_shape_than_its_source_named_is_misshapen() {
        assert!(!is_misshapen(512, 384, 1024, 768));
        assert!(!is_misshapen(512, 380, 1024, 768));
        assert!(is_misshapen(300, 300, 1024, 768));
        assert!(!is_misshapen(300, 300, 0, 0));
    }

    #[test]
    fn boxes_are_counted_by_class_overlap_and_nesting_above_the_score() {
        let boxes = [[0.0, 0.0, 0.5, 0.5], [0.1, 0.1, 0.3, 0.3], [0.6, 0.6, 0.65, 0.65], [0.0, 0.0, 1.0, 1.0]];
        let counts = count_boxes(&boxes, &[7, 7, 3, 9], &[0.9, 0.8, 0.5, 0.2], &mut Vec::new());
        // Two kinds, one pair of a kind, one overlapping pair, one nested pair, three things, one
        // small; the weak box counts nowhere.
        assert_eq!(counts, [2, 1, 1, 1, 3, 1]);
    }

    #[test]
    fn a_small_dataset_is_capped_and_its_surplus_goes_to_the_others() {
        let mut quotas = Vec::new();
        dataset_quotas(&[1_000_000, 1_000_000, 400], 3_000, QUOTA_ONE_IN, &mut quotas);
        assert_eq!(quotas[2], 20);
        assert_eq!(quotas[0], quotas[1]);
        assert_eq!(quotas.iter().sum::<usize>(), 3_000);
    }

    #[test]
    fn a_refused_row_takes_no_percentile_and_ranks_stay_inside_a_dataset() {
        let (scores, datasets) = ([0.5, f32::NAN, 0.1, 0.9, 0.2], [0, 0, 0, 1, 1]);
        let (mut order, mut percentiles) = (Vec::new(), vec![-1.0; 5]);
        percentiles_in_datasets(&scores, &datasets, &[false, true, false, false, false], &mut order, &mut percentiles);
        assert_eq!(percentiles, [1.0, -1.0, 0.0, 1.0, 0.0]);
    }

    #[test]
    fn a_packed_shard_holds_pictures_and_a_mixed_one_is_refused() {
        assert_eq!(Media::of(&schema_of(&["key", "tar_byte_offset"])).unwrap(), Media::Picture);
        assert_eq!(Media::of(&schema_of(&["mp4"])).unwrap(), Media::Clip);
        assert_eq!(Media::of(&schema_of(&["audio"])).unwrap(), Media::Recording);
        assert!(Media::of(&schema_of(&["key"])).is_err());
        assert!(Media::of(&schema_of(&["jpg", "mp4"])).is_err());
    }
}
