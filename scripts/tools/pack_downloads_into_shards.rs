//! Packs downloads into training shards: the pictures of a set into `.tar` files with a row for
//! each, the films of a dataset into clips, text pairs into sets, and the articles of USearchWiki
//! into retrieval pairs. `merge` rewrites the small shards of one subset into few.
//!
//! `clips write` cuts the films of a downloaded dataset into keyframe-aligned clips and packs them,
//! with the captions and labels whose spans overlap each, into training shards. A film shorter than
//! `WHOLE_BELOW_SECONDS` stays one clip; a longer one is split by ffmpeg's segment muxer at the
//! first keyframe after every `CLIP_SECONDS`, stream-copied. A film whose codec is outside
//! `DEMUXABLE_CODECS`, or whose pixels are other than 8-bit 4:2:0, which NVDEC alone decodes, is
//! first transcoded to 8-bit 4:2:0 H.264 with libx264, in the range it had. Only the first video
//! stream is kept, remuxed to MP4. Clips that some caption overlaps go to
//! `<output>/<dataset>/<release>/train/<captioned>-NNNNN.parquet`, the rest to
//! `<uncaptioned>-NNNNN.parquet`, with the names its set gives; a withheld film's clips go to
//! `test/excluded-overlap-<name>-NNNNN.parquet` instead. Shards are numbered after those held, each
//! worker taking every `threads`-th number from its own place, so a pass may leave gaps; they roll
//! near `SHARD_BYTES` of payload, with row groups bounded by `ROW_GROUP_BYTES`:
//!
//!     mp4         binary                  one keyframe-aligned clip
//!     captions    list<string>            the captions overlapping the clip
//!     grounding   list<string>            the labels overlapping the clip, empty when none
//!     video_id    string                  the film's name in its dataset
//!     corpus      string                  the dataset's name
//!     category    string                  the film's class, empty when none
//!     start_time  double                  the clip's start within the film, seconds
//!     end_time    double                  the clip's end within the film, seconds
//!     key         fixed_size_binary[32]   the SHA-256 of `mp4`
//!     item        fixed_size_binary[16]   `clip`, the film's SHA-256, 0, the start in milliseconds
//!     source      fixed_size_binary[16]   `file`, the film's SHA-256
//!
//! A film is skipped when the dataset's shards already hold it, by the column its set names;
//! when `<state>/<dataset>.tsv` journals it; when its source leaves it out; and when another film
//! of the same bytes was packed first. With `--bucket`, each complete shard is put there under the
//! key its path has below `--output`, and leaves `--output`. A film is journaled once every shard
//! holding its clips is complete and, with `--bucket`, put; where only some are, the journal names
//! them, and a rerun cuts the film again for the rest. Each subset's shard is completed only when
//! it is full or the pass ends, and `merge` rewrites the small shards of one subset into as few as
//! their bytes allow.
//!
//! File: scripts/tools/pack_downloads_into_shards.rs
//! Author: Ash Vardanian
//! Date: December 13, 2026

use std::collections::{BTreeMap, BTreeSet, HashSet};
use std::ffi::CString;
use std::fmt::{self, Write as _};
use std::fs::{self, File, OpenOptions};
use std::io::{ErrorKind, Read, Seek, SeekFrom, Write as _};
use std::num::NonZeroUsize;
use std::ops::Range;
use std::os::unix::ffi::OsStrExt;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::Arc;
use std::time::Instant;

use anyhow::{Context, Result, bail, ensure};
use arrow::array::{
    ArrayBuilder, ArrayRef, AsArray, BinaryBuilder, BooleanBuilder, FixedSizeBinaryArray, FixedSizeBinaryBuilder,
    Float64Builder, Int32Array, Int32Builder, Int64Builder, ListBuilder, RecordBatch, StringArray, StringBuilder,
    new_null_array,
};
use arrow::compute::cast;
use arrow::datatypes::{DataType, Field, Schema, SchemaRef};
use clap::{Args, Parser, Subcommand};
use corpus_tools::datasets::find_set;
use corpus_tools::datasets::wikipedia::{self, Export, HoldOut};
use corpus_tools::library::bucket_or_folder_store::{self, FOOTER, Object, Store, read_footer};
use corpus_tools::library::downloads_and_row_readers::{
    Dataset, Draw, Film, FilmReader, Films, Folders, Kept, Location, PAIRS_IN_GROUP, Pair, Picture, PictureWorker,
    ReadPairs, Reader, Role, Set, StoredCase,
};
use corpus_tools::library::parquet_and_tar_shards::{self, LISTED_COLUMNS};
use corpus_tools::library::row_keys_and_fingerprints::{self, Uuid, uuid};
use corpus_tools::library::worker_pools_and_footprint::{self, Footprint, try_fold, try_for_each};
use forkunion::{self as fu};
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
use parquet::arrow::{ArrowWriter, ProjectionMask};
use parquet::file::reader::ChunkReader;
use stringzilla as sz;

#[derive(Parser)]
#[command(about = "Packs downloads into training shards: pictures, clips of films, text pairs and Wikipedia")]
struct Arguments {
    #[command(subcommand)]
    verb: Verb,
}

#[derive(Subcommand)]
enum Verb {
    /// Packs the pictures of downloaded sets into training shards.
    Pictures(Pictures),
    /// Cuts the films of a downloaded dataset into clips and packs them into training shards.
    #[command(subcommand)]
    Clips(Clips),
    /// Rewrites the shards of one subset smaller than 1 GiB into as few as their bytes allow.
    Merge(Merge),
    /// Lists the stored extent of every clip or recording under a prefix, for
    /// `rewrite_bucket_shards write --new-columns`.
    Extents(Extents),
    /// Shapes downloaded text pairs into training shards.
    Pairs(Pairs),
    /// Retrieval pairs from the articles of USearchWiki.
    #[command(subcommand)]
    Wikipedia(Wikipedia),
}

#[derive(Subcommand)]
enum Clips {
    /// Reads and probes every film, and says what `write` would do with it, writing nothing.
    Plan(Pass),
    /// Cuts the films that are neither held nor journaled into new shards.
    Write(Pass),
}

#[derive(Subcommand)]
enum Wikipedia {
    /// Lists the articles that never train: the last of the shuffle beside those that hold test
    /// passages.
    HoldOut(HoldOut),
    /// Writes sections, links and aligned leads as Parquet shards, one language each where a row
    /// has one.
    Export(Export),
}

fn main() -> Result<()> {
    match Arguments::parse().verb {
        Verb::Pictures(arguments) => pack_pictures(&arguments, &mut worker_pools_and_footprint::spawn(None)?),
        Verb::Clips(Clips::Plan(pass)) => pack_clips(&pass, Depth::Probe),
        Verb::Clips(Clips::Write(pass)) => pack_clips(&pass, Depth::Cut),
        Verb::Merge(arguments) => merge_subset(&arguments),
        Verb::Extents(arguments) => {
            list_extents(&arguments, &mut worker_pools_and_footprint::spawn(arguments.threads)?)
        }
        Verb::Pairs(arguments) => pack_pairs(&arguments, &mut worker_pools_and_footprint::spawn(None)?),
        Verb::Wikipedia(verb) => {
            match verb {
                Wikipedia::HoldOut(arguments) => {
                    wikipedia::hold_out(&arguments, &mut worker_pools_and_footprint::spawn(None)?)
                }
                Wikipedia::Export(arguments) => wikipedia::export(
                    &arguments,
                    &mut worker_pools_and_footprint::spawn(NonZeroUsize::new(arguments.threads))?,
                ),
            }?;
            eprintln!("peak memory {}", worker_pools_and_footprint::peak_memory()?);
            Ok(())
        }
    }
}

const PICTURES_IN_SHARD: usize = 5_000;
const PICTURES_IN_GROUP: usize = 1_000;

#[derive(Args)]
struct Pictures {
    /// The sets to pack, each into `<output>/<set>/v4/{train,test}`
    #[arg(required = true)]
    sets: Vec<String>,
    /// Folder of the downloaded sources, each named `<owner>--<name>`
    #[arg(long)]
    sources: PathBuf,
    #[arg(long)]
    output: PathBuf,
}

fn texts<'a>(pictures: &'a [Picture], text: impl Fn(&'a Picture) -> Option<&'a str>) -> ArrayRef {
    Arc::new(StringArray::from_iter(pictures.iter().map(text)))
}

fn digests<'a>(pictures: &'a [Picture], digest: impl Fn(&'a Picture) -> &'a [u8]) -> Result<ArrayRef> {
    Ok(Arc::new(FixedSizeBinaryArray::try_from_iter(pictures.iter().map(digest))?))
}

fn lists<'a, Row: Iterator<Item = &'a str>>(pictures: &'a [Picture], row: impl Fn(&'a Picture) -> Row) -> ArrayRef {
    let mut lists = ListBuilder::new(StringBuilder::new()).with_field(Field::new("element", DataType::Utf8, true));
    pictures.iter().for_each(|picture| lists.append_value(row(picture).map(Some)));
    Arc::new(lists.finish())
}

/// Writes one shard and its `.tar`, and returns the bytes of both. `classes` holds, in plain words,
/// all that each collection marks: only those are known to be absent where they are not marked.
fn write_picture_shard(
    path: &Path,
    set: &str,
    domain: &str,
    set_texts: &str,
    pictures: &[Picture],
    classes: &BTreeMap<Option<&str>, BTreeSet<&str>>,
) -> Result<u64> {
    let jpegs = pictures.iter().map(|picture| (&picture.key, picture.jpeg.as_slice()));
    let [offsets, lengths] = parquet_and_tar_shards::write_tar(path, jpegs)?;
    let sides = |side: fn(&Picture) -> usize| -> Result<ArrayRef> {
        let sides = pictures.iter().map(|picture| i32::try_from(side(picture)));
        Ok(Arc::new(Int32Array::from(sides.collect::<Result<Vec<_>, _>>()?)))
    };
    let is_addressed = pictures.iter().any(|picture| picture.metadata.address.is_some());
    let text = |range: &Option<Range<usize>>| range.as_ref().map(|range| &set_texts[range.clone()]);
    // One list of a shard's columns, and only the arrays that the shard has.
    let mut columns: Vec<(&str, ArrayRef, bool)> = Vec::with_capacity(18);
    columns.extend([
        ("key", digests(pictures, |picture| &picture.key)?, false),
        ("tar_byte_offset", offsets, true),
        ("tar_byte_length", lengths, true),
        ("dataset", texts(pictures, |_| Some(set)), true),
        ("split", texts(pictures, |picture| Some(picture.metadata.split)), true),
        ("domain", texts(pictures, |_| Some(domain)), true),
        ("primary_language", texts(pictures, |_| Some("en")), true),
        ("license", texts(pictures, |picture| Some(picture.metadata.license)), true),
        ("original_width", sides(|picture| picture.original[0])?, true),
        ("original_height", sides(|picture| picture.original[1])?, true),
        ("stored_width", sides(|picture| picture.stored[0])?, true),
        ("stored_height", sides(|picture| picture.stored[1])?, true),
    ]);
    if is_addressed {
        columns.push(("address", texts(pictures, |picture| text(&picture.metadata.address)), true));
        let captions = lists(pictures, |picture| text(&picture.metadata.caption).into_iter());
        columns.push(("original_caption_english", captions, true));
    } else {
        let absent = lists(pictures, |picture| {
            let is_shown = |class: &str| picture.metadata.labels.iter().any(|&(_, name)| name == class);
            classes[&picture.metadata.collection].iter().copied().filter(move |class| !is_shown(class))
        });
        let original = lists(pictures, |picture| picture.metadata.labels.iter().map(|&(name, _)| name));
        let shown = lists(pictures, |picture| picture.metadata.labels.iter().map(|&(_, name)| name));
        columns.push(("collection", texts(pictures, |picture| picture.metadata.collection), true));
        columns.push(("original_grounding", original, true));
        columns.push(("class_grounding", shown, true));
        columns.push(("other_class_grounding", absent, true));
    }
    columns.push(("item", digests(pictures, |picture| &picture.item)?, false));
    columns.push(("source", digests(pictures, |picture| &picture.item)?, false));
    let batch = RecordBatch::try_from_iter_with_nullable(columns)?;
    let mut writer = parquet_and_tar_shards::writer(File::create_new(path)?, batch.schema(), PICTURES_IN_GROUP)?;
    writer.write(&batch)?;
    writer.close()?;
    Ok(fs::metadata(path.with_extension("tar"))?.len() + fs::metadata(path)?.len())
}

/// Writes the pictures that the workers kept into the shards of the set's train and test.
fn write_pictures(
    output: &Path,
    set: &str,
    domain: &str,
    mut workers: Vec<PictureWorker>,
    pool: &mut fu::ThreadPool,
    footprint: &mut Footprint,
) -> Result<()> {
    workers.iter_mut().try_for_each(PictureWorker::name_kept)?;
    footprint.read += workers.iter().map(|worker| worker.read).sum::<u64>();
    let offered: usize = workers.iter().map(|worker| worker.offered).sum();
    let refused: usize = workers.iter().map(|worker| worker.refused).sum();
    let misshapen: usize = workers.iter().map(|worker| worker.misshapen).sum();
    let mut formats = [0; 4];
    for worker in &workers {
        formats.iter_mut().zip(worker.refused_formats).for_each(|(count, of_worker)| *count += of_worker);
    }
    // The workers' texts become one arena, and each picture's places move by its worker's start.
    let mut set_texts = String::with_capacity(workers.iter().map(|worker| worker.texts.len()).sum());
    let mut pictures = Vec::with_capacity(workers.iter().map(|worker| worker.pictures.len()).sum());
    for mut worker in workers {
        let start = set_texts.len();
        set_texts.push_str(&worker.texts);
        for picture in &mut worker.pictures {
            for range in [&mut picture.metadata.address, &mut picture.metadata.caption].into_iter().flatten() {
                *range = start + range.start..start + range.end;
            }
        }
        pictures.append(&mut worker.pictures);
    }
    let is_test = |picture: &Picture| picture.metadata.split == "test";
    // The same file twice stays once, in the test if it is there.
    pictures.sort_unstable_by_key(|picture| (picture.item, !is_test(picture)));
    let before = pictures.len();
    pictures.dedup_by_key(|picture| picture.item);
    println!("{set}: {offered} pictures, {refused} do not decode, {} repeat a file", before - pictures.len());
    println!(
        "{set}: {misshapen} are no longer of their source's shape; refused as PNG {}, WebP {}, GIF {}, other {}",
        formats[0], formats[1], formats[2], formats[3]
    );
    for case in [StoredCase::Arrived, StoredCase::Recoded, StoredCase::Shrunk, StoredCase::Encoded] {
        let of_case = pictures.iter().filter(|picture| picture.case == case);
        let (count, bytes) = of_case.fold((0, 0), |(count, bytes), picture| (count + 1, bytes + picture.jpeg.len()));
        println!("{set}: {count} pictures stored as {case:?}, {bytes} bytes");
    }
    let mut classes = BTreeMap::<_, BTreeSet<&str>>::new();
    for picture in &pictures {
        let names = picture.metadata.labels.iter().map(|&(_, name)| name);
        classes.entry(picture.metadata.collection).or_default().extend(names);
    }
    let (tests, training): (Vec<_>, Vec<_>) = pictures.into_iter().partition(is_test);
    for (split, pictures) in [("train", training), ("test", tests)] {
        let folder = output.join(set).join("v4").join(split);
        fs::create_dir_all(&folder)?;
        let by_shard: Vec<&[Picture]> = pictures.chunks(PICTURES_IN_SHARD).collect();
        let mut written = vec![0; pool.threads_count()];
        try_fold(pool, by_shard.len(), &mut written, |written, shard| {
            let path = folder.join(format!("all-{shard:05}.parquet"));
            *written += write_picture_shard(&path, set, domain, &set_texts, by_shard[shard], &classes)?;
            Ok(())
        })?;
        footprint.written += written.iter().sum::<u64>();
        println!("{set}: {} pictures in {split}", pictures.len());
    }
    Ok(())
}

fn pack_pictures(arguments: &Pictures, pool: &mut fu::ThreadPool) -> Result<()> {
    let mut footprint = Footprint::start();
    for set in &arguments.sets {
        let mut workers = (0..pool.threads_count()).map(|_| PictureWorker::new()).collect::<Result<Vec<_>>>()?;
        let (dataset, found) = find_set(set)?;
        let Reader::Pictures { domain, read } = found.reader else { bail!("{set} holds no pictures") };
        read(&dataset.download_folder(&arguments.sources), &mut workers, pool).with_context(|| set.clone())?;
        ensure!(workers.iter().any(|worker| worker.offered > 0), "{set} has no pictures");
        write_pictures(&arguments.output, set, domain, workers, pool, &mut footprint)?;
    }
    footprint.print()
}

/// How long a clip runs before the next keyframe ends it, as ffmpeg's segment muxer reads it.
const CLIP_SECONDS: &str = "10.0";
const WHOLE_BELOW_SECONDS: f64 = 20.0;
const SHARD_BYTES: usize = 1 << 30;
const ROW_GROUP_BYTES: usize = 128 << 20;
/// What a worker reads a film by.
const BUFFER_BYTES: usize = 8 << 20;
/// The ffprobe names of the codecs `uform::media::video_codec_t` carries.
const DEMUXABLE_CODECS: [&str; 7] = ["h264", "hevc", "vp9", "av1", "mpeg2video", "mpeg4", "vc1"];
/// The ffprobe names of 8-bit 4:2:0 pixels, in limited and in full range.
const NVDEC_PIXELS: [&str; 2] = ["yuv420p", "yuvj420p"];
const X264: [&str; 6] = ["-c:v", "libx264", "-preset", "veryfast", "-crf", "20"];
/// Each worker runs one ffmpeg at a time on one thread, so the children stay within `--threads`.
const TOOL_THREADS: [&str; 2] = ["-threads", "1"];
const SPLITS: [&str; 2] = ["train", "test"];

#[derive(Args)]
struct Merge {
    /// The start of the subset's keys, as `pe-video/v4/test/excluded-overlap-human`.
    prefix: String,
    /// The bucket that holds the subset.
    #[arg(long, required_unless_present = "output", conflicts_with = "output")]
    bucket: Option<String>,
    #[arg(long, default_value = "eu-north-1")]
    region: String,
    /// A folder laid out like the bucket that holds the subset, in place of a bucket.
    #[arg(long)]
    output: Option<PathBuf>,
    /// Where each merged shard is written before it is put.
    #[arg(long)]
    scratch: PathBuf,
}

#[derive(Args)]
struct Pass {
    /// The set, as a `datasets/*.rs` file names it, such as `nexar` or `pe-video-human`
    set: String,
    /// The dataset's download.
    #[arg(long)]
    sources: PathBuf,
    /// A folder laid out like the bucket; shards go into `<dataset>/<release>/<split>`.
    #[arg(long)]
    output: PathBuf,
    #[arg(long, default_value = "v4")]
    release: String,
    /// Where the journal of finished films is kept, one file per dataset.
    #[arg(long)]
    state: PathBuf,
    /// Where each worker transcodes and cuts, in a folder of its own.
    #[arg(long)]
    scratch: PathBuf,
    /// A file of `video_id`s, one to a line, whose clips go to the test subsets instead of train.
    #[arg(long)]
    withhold: Option<PathBuf>,
    /// The bucket that holds the dataset's shards. Each new shard is put there once complete, and
    /// leaves `--output`; without it, the shards stay in `--output`, which then holds the dataset.
    #[arg(long)]
    bucket: Option<String>,
    #[arg(long, default_value = "eu-north-1")]
    region: String,
    /// Workers, each running one ffmpeg of one thread at a time; by default every core the process
    /// may run on.
    #[arg(long)]
    threads: Option<NonZeroUsize>,
    /// Gigabytes the output's volume keeps free: a worker stops before a film once it has less.
    #[arg(long, default_value_t = 250)]
    keep_free: u64,
}

/// Why a film is dropped: a tool refused it, and would again on a rerun.
#[derive(Debug)]
struct Refusal(String);

impl fmt::Display for Refusal {
    fn fmt(&self, out: &mut fmt::Formatter) -> fmt::Result {
        out.write_str(&self.0)
    }
}

impl std::error::Error for Refusal {}

/// Runs a tool and returns what it printed, or refuses the film with the last line of its errors.
fn run_tool(command: &mut Command) -> Result<Vec<u8>> {
    let tool = command.get_program().to_string_lossy().into_owned();
    let output = command.stdin(Stdio::null()).output().with_context(|| format!("{tool} does not start"))?;
    if output.status.success() {
        return Ok(output.stdout);
    }
    let errors = String::from_utf8_lossy(&output.stderr);
    let last = errors.trim().rsplit('\n').next().filter(|line| !line.is_empty());
    Err(Refusal(format!("{tool}: {}", last.map_or_else(|| output.status.to_string(), str::to_string))).into())
}

/// What ffprobe says of a film's first video stream, and how long the film runs.
struct Probe {
    codec: String,
    pixels: String,
    /// `pc` for full range, `tv` for limited, or what else ffprobe says.
    range: String,
    seconds: f64,
}

impl Probe {
    fn is_demuxable(&self) -> bool {
        DEMUXABLE_CODECS.contains(&self.codec.as_str())
    }

    fn needs_transcoding(&self) -> bool {
        !self.is_demuxable() || !NVDEC_PIXELS.contains(&self.pixels.as_str())
    }

    /// The range a transcode keeps, as ffmpeg names it.
    fn kept_range(&self) -> &'static str {
        if self.pixels.starts_with("yuvj") || self.range == "pc" { "pc" } else { "tv" }
    }
}

fn probe(input: &str) -> Result<Probe> {
    let mut command = Command::new("ffprobe");
    command.args(["-v", "error", "-select_streams", "v:0", "-of", "default=noprint_wrappers=1"]);
    command.args(["-show_entries", "stream=codec_name,pix_fmt,color_range:format=duration"]).arg(input);
    let report = run_tool(&mut command)?;
    let mut probe = Probe { codec: String::new(), pixels: String::new(), range: String::new(), seconds: 0.0 };
    for line in String::from_utf8_lossy(&report).lines() {
        match line.split_once('=') {
            Some(("codec_name", codec)) => probe.codec = codec.into(),
            Some(("pix_fmt", pixels)) => probe.pixels = pixels.into(),
            Some(("color_range", range)) => probe.range = range.into(),
            Some(("duration", seconds)) => probe.seconds = seconds.parse().unwrap_or(0.0),
            _ => {}
        }
    }
    if probe.codec.is_empty() {
        return Err(Refusal("no video stream".into()).into());
    }
    Ok(probe)
}

/// What the engine sizes a stored clip or recording by.
struct StoredExtent {
    /// Of the first video stream; none in a recording.
    width: Option<i32>,
    height: Option<i32>,
    /// The packets of that stream, counted, since few containers state their frames.
    frames: Option<i32>,
    seconds: f64,
}

/// The extent of a stored clip or recording, which ffprobe reads by counting its packets.
fn probe_extent(input: &str) -> Result<StoredExtent> {
    let mut command = Command::new("ffprobe");
    command.args(["-v", "error", "-count_packets", "-of", "default=noprint_wrappers=1"]);
    command.args(["-show_entries", "stream=codec_type,width,height,nb_read_packets:format=duration"]).arg(input);
    let report = run_tool(&mut command)?;
    let mut extent = StoredExtent { width: None, height: None, frames: None, seconds: 0.0 };
    // ffprobe prints a stream's entries in its own order, so they are gathered for each stream.
    let (mut kind, mut width, mut height, mut packets) = ("", None, None, None);
    let mut close_stream = |kind: &str, width: Option<i32>, height: Option<i32>, packets: Option<i32>| {
        // A picture inside a sound file is a video stream of one packet, and no film.
        if kind == "video" && extent.width.is_none() && packets.is_some_and(|packets| packets > 1) {
            (extent.width, extent.height, extent.frames) = (width, height, packets);
        }
    };
    for line in str::from_utf8(&report)?.lines() {
        match line.split_once('=') {
            Some(("codec_type", next)) => {
                close_stream(kind, width, height, packets);
                (kind, width, height, packets) = (next, None, None, None);
            }
            Some(("width", value)) => width = value.parse().ok(),
            Some(("height", value)) => height = value.parse().ok(),
            Some(("nb_read_packets", value)) => packets = value.parse().ok(),
            Some(("duration", value)) => {
                close_stream(kind, width, height, packets);
                kind = "";
                extent.seconds = value.parse().unwrap_or(0.0);
            }
            _ => {}
        }
    }
    close_stream(kind, width, height, packets);
    if !extent.seconds.is_finite() || extent.seconds <= 0.0 {
        return Err(Refusal(format!("{input} states no length")).into());
    }
    Ok(extent)
}

/// Whether a film has a sound track, read from its header alone.
fn has_sound(input: &str) -> Result<bool> {
    let mut command = Command::new("ffprobe");
    command.args(["-v", "error", "-select_streams", "a:0", "-show_entries", "stream=codec_name", "-of", "csv=p=0"]);
    Ok(!run_tool(command.arg(input))?.trim_ascii().is_empty())
}

/// The decimal digits of `value`, written at the end of `digits`.
fn decimal(mut value: u64, digits: &mut [u8; 20]) -> &[u8] {
    let mut start = digits.len();
    loop {
        start -= 1;
        digits[start] = b'0' + (value % 10) as u8;
        value /= 10;
        if value == 0 {
            return &digits[start..];
        }
    }
}

fn from_hex(text: &str) -> Option<[u8; 32]> {
    let mut digest = [0; 32];
    for (byte, pair) in digest.iter_mut().zip(text.as_bytes().chunks(2)) {
        *byte = u8::from_str_radix(std::str::from_utf8(pair).ok()?, 16).ok()?;
    }
    Some(digest)
}

fn schema() -> SchemaRef {
    let texts = DataType::List(Arc::new(element()));
    let text = |name: &str| Field::new(name, DataType::Utf8, true);
    let seconds = |name: &str| Field::new(name, DataType::Float64, true);
    Arc::new(Schema::new(vec![
        Field::new("mp4", DataType::Binary, true),
        Field::new("captions", texts.clone(), true),
        Field::new("grounding", texts, true),
        text("video_id"),
        text("corpus"),
        text("category"),
        seconds("start_time"),
        seconds("end_time"),
        Field::new("stored_width", DataType::Int32, true),
        Field::new("stored_height", DataType::Int32, true),
        Field::new("stored_frames", DataType::Int32, true),
        seconds("stored_seconds"),
        Field::new("film_has_sound", DataType::Boolean, true),
        Field::new("key", DataType::FixedSizeBinary(32), false),
        Field::new("item", DataType::FixedSizeBinary(16), false),
        Field::new("source", DataType::FixedSizeBinary(16), false),
    ]))
}

fn element() -> Field {
    Field::new("element", DataType::Utf8, true)
}

/// The rows of one row group as they are cut.
struct Columns {
    mp4: BinaryBuilder,
    captions: ListBuilder<StringBuilder>,
    grounding: ListBuilder<StringBuilder>,
    video_id: StringBuilder,
    corpus: StringBuilder,
    category: StringBuilder,
    start_time: Float64Builder,
    end_time: Float64Builder,
    stored_width: Int32Builder,
    stored_height: Int32Builder,
    stored_frames: Int32Builder,
    stored_seconds: Float64Builder,
    film_has_sound: BooleanBuilder,
    item: FixedSizeBinaryBuilder,
    source: FixedSizeBinaryBuilder,
}

impl Columns {
    fn new() -> Self {
        Self {
            mp4: BinaryBuilder::new(),
            captions: ListBuilder::new(StringBuilder::new()).with_field(element()),
            grounding: ListBuilder::new(StringBuilder::new()).with_field(element()),
            video_id: StringBuilder::new(),
            corpus: StringBuilder::new(),
            category: StringBuilder::new(),
            start_time: Float64Builder::new(),
            end_time: Float64Builder::new(),
            stored_width: Int32Builder::new(),
            stored_height: Int32Builder::new(),
            stored_frames: Int32Builder::new(),
            stored_seconds: Float64Builder::new(),
            film_has_sound: BooleanBuilder::new(),
            item: FixedSizeBinaryBuilder::new(16),
            source: FixedSizeBinaryBuilder::new(16),
        }
    }

    /// The buffered clips as one batch, each keyed by the SHA-256 of its `mp4`, hashed together.
    fn finish(&mut self, schema: &SchemaRef) -> Result<RecordBatch> {
        let mp4 = self.mp4.finish();
        let mut keys = Vec::new();
        row_keys_and_fingerprints::sha256_many(&mp4.iter().flatten().collect::<Vec<_>>(), &mut keys)?;
        let columns: Vec<ArrayRef> = vec![
            Arc::new(mp4),
            Arc::new(self.captions.finish()),
            Arc::new(self.grounding.finish()),
            Arc::new(self.video_id.finish()),
            Arc::new(self.corpus.finish()),
            Arc::new(self.category.finish()),
            Arc::new(self.start_time.finish()),
            Arc::new(self.end_time.finish()),
            Arc::new(self.stored_width.finish()),
            Arc::new(self.stored_height.finish()),
            Arc::new(self.stored_frames.finish()),
            Arc::new(self.stored_seconds.finish()),
            Arc::new(self.film_has_sound.finish()),
            Arc::new(FixedSizeBinaryArray::try_from_iter(keys.iter())?),
            Arc::new(self.item.finish()),
            Arc::new(self.source.finish()),
        ];
        Ok(RecordBatch::try_new(schema.clone(), columns)?)
    }
}

/// A set of byte strings in one arena, sorted by their hash.
#[derive(Default)]
struct Keys {
    bytes: Vec<u8>,
    keys: Vec<(u64, Range<usize>)>,
}

impl Keys {
    fn insert(&mut self, key: &[u8]) {
        let start = self.bytes.len();
        self.bytes.extend_from_slice(key);
        self.keys.push((sz::hash(key, 0), start..self.bytes.len()));
    }

    fn seal(&mut self) {
        let Self { bytes, keys } = self;
        keys.sort_unstable_by(|(left, left_range), (right, right_range)| {
            left.cmp(right).then_with(|| bytes[left_range.clone()].cmp(&bytes[right_range.clone()]))
        });
        keys.dedup_by(|(right, right_range), (left, left_range)| {
            left == right && bytes[left_range.clone()] == bytes[right_range.clone()]
        });
    }

    fn contains(&self, key: &[u8]) -> bool {
        let hash = sz::hash(key, 0);
        let first = self.keys.partition_point(|(held, _)| *held < hash);
        let mut equal = self.keys[first..].iter().take_while(|(held, _)| *held == hash);
        equal.any(|(_, range)| &self.bytes[range.clone()] == key)
    }
}

/// The films a journal lists, by SHA-256, with the `video_id` of each line and, for a film only
/// part written, the bits of the subsets whose complete shards hold its clips.
#[derive(Default)]
struct Journal {
    video_ids: String,
    lines: Vec<([u8; 32], Range<usize>, Option<u8>)>,
    /// The `video_id`s of films only part written, which the held shards don't hold back.
    partial: Keys,
}

impl Journal {
    fn read(path: &Path) -> Result<Self> {
        let mut journal = Self::default();
        let text = match fs::read_to_string(path) {
            Ok(text) => text,
            Err(error) if error.kind() == ErrorKind::NotFound => return Ok(journal),
            Err(error) => return Err(error).context(path.display().to_string()),
        };
        for line in text.lines() {
            let mut fields = line.split('\t');
            if let (Some(digest), Some(video_id)) = (fields.next().and_then(from_hex), fields.next()) {
                let part = fields.next().and_then(|outcome| outcome.strip_prefix("part ")?.parse().ok());
                if part.is_some() {
                    journal.partial.insert(video_id.as_bytes());
                }
                let start = journal.video_ids.len();
                journal.video_ids.push_str(video_id);
                journal.lines.push((digest, start..journal.video_ids.len(), part));
            }
        }
        journal.lines.sort_unstable_by_key(|(digest, ..)| *digest);
        journal.partial.seal();
        Ok(journal)
    }

    /// The `video_id` of each line of this SHA-256, and the subsets written where only part is.
    fn lines_of(&self, digest: &[u8; 32]) -> impl Iterator<Item = (&str, Option<u8>)> {
        let first = self.lines.partition_point(|(held, ..)| held < digest);
        let lines = self.lines[first..].iter().take_while(move |(held, ..)| held == digest);
        lines.map(|(_, video_id, part)| (&self.video_ids[video_id.clone()], *part))
    }
}

/// The column of a held shard that says which films are packed.
const HELD_COLUMN: &str = "video_id";

/// A set of films, as its dataset's file describes it.
#[derive(Clone, Copy)]
struct FilmSet {
    dataset: &'static Dataset,
    name: &'static str,
    /// The set's folder in the bucket.
    folder: &'static str,
    reader: FilmReader,
}

impl FilmSet {
    /// Whether a shard is of another set that shares the folder, whose films this one may hold too.
    fn is_of_another(&self, stem: &str) -> bool {
        let stem = stem.strip_prefix("excluded-overlap-").unwrap_or(stem);
        let subsets =
            self.dataset.sets.iter().filter(|set| set.folder == self.folder).flat_map(|set| match &set.reader {
                Reader::Films(reader) => reader.subsets.as_slice(),
                _ => &[],
            });
        let mut others = subsets.filter(|name| !self.reader.subsets.contains(name));
        others.any(|name| stem.strip_prefix(name).is_some_and(|rest| rest.starts_with('-')))
    }

    fn find(name: &str) -> Result<Self> {
        let (dataset, Set { name, folder, reader }) = find_set(name)?;
        let Reader::Films(reader) = *reader else { bail!("{name} holds no films") };
        Ok(Self { dataset, name, folder, reader })
    }
}

/// The shards a subset of the dataset goes into: the split's folder and the start of their names.
struct Shelf {
    split: &'static str,
    name: String,
}

/// What happens to a shard once it is complete.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Delivery {
    /// It stays where it was written, which is the store.
    Keep,
    /// It is put into the store, then removed from where it was written.
    Put,
}

/// Where the dataset's shards are held: a store, the start of their keys in it, and how a new
/// shard gets there.
struct Home {
    store: Store,
    root: String,
    delivery: Delivery,
}

impl Home {
    fn of(pass: &Pass, set: &FilmSet) -> Result<Self> {
        Ok(match &pass.bucket {
            Some(bucket) => Home {
                store: Store::bucket(bucket.clone(), pass.region.clone())?,
                root: format!("{}/{}/", set.folder, pass.release),
                delivery: Delivery::Put,
            },
            None => {
                let local = local_folder(pass, set);
                Home {
                    store: Store::Folder { input: local.clone(), output: local },
                    root: String::new(),
                    delivery: Delivery::Keep,
                }
            }
        })
    }
}

/// `<output>/<dataset>/<release>`, which holds the folder of each split.
fn local_folder(pass: &Pass, set: &FilmSet) -> PathBuf {
    pass.output.join(set.folder).join(&pass.release)
}

/// The captioned and uncaptioned subsets of train, and the same withheld into test.
fn shelves(set: &FilmSet) -> [Shelf; 4] {
    let [captioned, uncaptioned] = set.reader.subsets;
    [
        Shelf { split: "train", name: captioned.into() },
        Shelf { split: "train", name: uncaptioned.into() },
        Shelf { split: "test", name: format!("excluded-overlap-{captioned}") },
        Shelf { split: "test", name: format!("excluded-overlap-{uncaptioned}") },
    ]
}

/// The films of a dataset, and what its shards and its journal already hold.
struct Inventory {
    set: FilmSet,
    films: Films,
    /// Where shards are written, one folder per split.
    local: PathBuf,
    shelves: [Shelf; 4],
    held: Keys,
    shards: usize,
    /// The shards without the dedup column, which hold no film back.
    unread: Vec<String>,
    /// The number each shelf's next shard takes.
    numbers: [usize; 4],
    withheld: Keys,
    journal_path: PathBuf,
    journal: Journal,
}

impl Inventory {
    fn new(pass: &Pass, home: &Home, footprint: &mut Footprint) -> Result<Self> {
        let set = FilmSet::find(&pass.set)?;
        let sources = fs::canonicalize(&pass.sources).with_context(|| pass.sources.display().to_string())?;
        let mut films = Films::default();
        (set.reader.list)(&sources, &mut films)
            .with_context(|| format!("{} under {}", set.folder, sources.display()))?;
        ensure!(!films.listed.is_empty(), "{} lists no films under {}", set.folder, sources.display());
        let mut withheld = Keys::default();
        if let Some(list) = &pass.withhold {
            let list = fs::read_to_string(list).with_context(|| list.display().to_string())?;
            list.lines()
                .map(str::trim)
                .filter(|line| !line.is_empty())
                .for_each(|line| withheld.insert(line.as_bytes()));
            withheld.seal();
        }
        let shelves = shelves(&set);
        let journal_path = pass.state.join(format!("{}.tsv", set.name));
        let mut inventory = Self {
            journal: Journal::read(&journal_path)?,
            journal_path,
            local: local_folder(pass, &set),
            set,
            films,
            shelves,
            held: Keys::default(),
            shards: 0,
            unread: Vec::new(),
            numbers: [0; 4],
            withheld,
        };
        inventory.read_shards(home, footprint)?;
        Ok(inventory)
    }

    /// Reads the dedup column of every shard the store holds in a split, and numbers each shelf
    /// after its last shard.
    fn read_shards(&mut self, home: &Home, footprint: &mut Footprint) -> Result<()> {
        if let Store::Folder { input, .. } = &home.store
            && !input.exists()
        {
            return Ok(());
        }
        for object in home.store.list(&home.root)? {
            let Some((split, name)) = object.key.strip_prefix(&home.root).and_then(|key| key.split_once('/')) else {
                continue;
            };
            let Some(stem) = name.strip_suffix(".parquet").filter(|stem| !stem.contains('/')) else {
                continue;
            };
            if !SPLITS.contains(&split) || self.set.is_of_another(stem) {
                continue;
            }
            for (number, shelf) in self.numbers.iter_mut().zip(&self.shelves) {
                let digits = stem.strip_prefix(shelf.name.as_str()).and_then(|rest| rest.strip_prefix('-'));
                if let (true, Some(Ok(found))) = (shelf.split == split, digits.map(str::parse::<usize>)) {
                    *number = (*number).max(found + 1);
                }
            }
            let read = |range| home.store.read(&object, std::slice::from_ref(&range), footprint);
            let (_, footer, _) = read_footer(&object, FOOTER, read).with_context(|| object.key.clone())?;
            let leaves = footer.parquet_schema().columns();
            let Some(at) = leaves.iter().position(|leaf| leaf.path().parts() == [HELD_COLUMN]) else {
                self.unread.push(object.key);
                continue;
            };
            let chunks = footer.metadata().row_groups().iter().map(|group| {
                let (start, length) = group.column(at).byte_range();
                start..start + length
            });
            let chunks: Vec<_> = chunks.collect();
            let pieces = home.store.read(&object, &chunks, footprint)?;
            let mask = ProjectionMask::leaves(footer.parquet_schema(), [at]);
            for batch in
                ParquetRecordBatchReaderBuilder::new_with_metadata(pieces, footer).with_projection(mask).build()?
            {
                let keys = cast(batch?.column(0), &DataType::LargeBinary)?;
                keys.as_binary::<i64>().iter().flatten().for_each(|key| self.held.insert(key));
            }
            self.shards += 1;
        }
        self.held.seal();
        Ok(())
    }
}

/// How far a pass takes each film.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Depth {
    /// It reads and probes the film, as `plan` does.
    Probe,
    /// It cuts and packs the film, as `write` does.
    Cut,
}

/// What every worker reads: the films, what is already done, and where the shards go.
struct Run<'a> {
    inventory: &'a Inventory,
    home: &'a Home,
    depth: Depth,
    /// The payload past which a subset's open shard is completed.
    shard_bytes: usize,
    schema: SchemaRef,
    /// How many workers number shards: each takes every `workers`-th number of a shelf.
    workers: usize,
    /// The output's folder, as the volume whose free space is kept.
    volume: CString,
    keep_free: u64,
}

impl Run<'_> {
    /// Stops a worker before a film that could leave the output's volume under `--keep-free`.
    fn ensure_free(&self) -> Result<()> {
        // SAFETY: `statvfs` is plain data that the call fills, and `volume` ends in a zero.
        let mut found: libc::statvfs = unsafe { std::mem::zeroed() };
        let status = unsafe { libc::statvfs(self.volume.as_ptr(), &mut found) };
        ensure!(status == 0, "statvfs {:?}: {}", self.volume, std::io::Error::last_os_error());
        let free = found.f_bavail as u64 * found.f_frsize as u64;
        ensure!(free >= self.keep_free, "{free} bytes free on the output's volume, under --keep-free");
        Ok(())
    }
}

/// A shard being written under its pending name.
struct Shard {
    writer: ArrowWriter<File>,
    name: String,
    path: PathBuf,
    pending: PathBuf,
    payload: usize,
    rows: usize,
}

/// The clips of one shelf that a worker has cut, and the shard they go into.
struct Subset {
    shelf: usize,
    columns: Columns,
    /// Payload in `columns`, written as one row group past `ROW_GROUP_BYTES`.
    buffered: usize,
    shard: Option<Shard>,
    /// The number the next shard this worker opens on the shelf takes.
    number: usize,
}

impl Subset {
    fn new(shelf: usize, number: usize) -> Self {
        Self { shelf, columns: Columns::new(), buffered: 0, shard: None, number }
    }

    fn is_full(&self, shard_bytes: usize) -> bool {
        self.shard.as_ref().map_or(0, |shard| shard.payload) + self.buffered >= shard_bytes
    }

    /// Writes the buffered clips as one row group, opening a shard if none is open.
    fn flush(&mut self, run: &Run) -> Result<()> {
        if self.columns.mp4.len() == 0 {
            return Ok(());
        }
        let shard = match &mut self.shard {
            Some(shard) => shard,
            None => {
                let shelf = &run.inventory.shelves[self.shelf];
                let name = format!("{}-{:05}.parquet", shelf.name, self.number);
                self.number += run.workers;
                let folder = run.inventory.local.join(shelf.split);
                fs::create_dir_all(&folder)?;
                let path = folder.join(&name);
                let mut pending = path.clone().into_os_string();
                pending.push(".part");
                let pending = PathBuf::from(pending);
                let file = File::create_new(&pending).with_context(|| pending.display().to_string())?;
                let writer = parquet_and_tar_shards::writer(file, run.schema.clone(), usize::MAX)?;
                self.shard.insert(Shard { writer, name, path, pending, payload: 0, rows: 0 })
            }
        };
        let batch = self.columns.finish(&run.schema)?;
        shard.writer.write(&batch)?;
        shard.writer.flush()?;
        shard.rows += batch.num_rows();
        shard.payload += self.buffered;
        self.buffered = 0;
        Ok(())
    }

    /// Completes the open shard under its own name, and puts it into the store where it must; a
    /// shard put is counted as the store takes it, and one kept as it is written.
    fn close(&mut self, run: &Run, footprint: &mut Footprint) -> Result<()> {
        self.flush(run)?;
        let Some(shard) = self.shard.take() else {
            return Ok(());
        };
        shard.writer.close()?;
        fs::rename(&shard.pending, &shard.path)?;
        let bytes = fs::metadata(&shard.path)?.len();
        match run.home.delivery {
            Delivery::Keep => {
                footprint.written += bytes;
                println!("{}\t{} clips\t{bytes} bytes", shard.path.display(), shard.rows);
            }
            Delivery::Put => {
                let key = format!("{}{}/{}", run.home.root, run.inventory.shelves[self.shelf].split, shard.name);
                put(&run.home.store, &key, &shard.path, footprint)?;
                println!("{key}\t{} clips\t{bytes} bytes\tput", shard.rows);
            }
        }
        Ok(())
    }
}

/// Puts a complete shard into the store as a new object, then removes it from where it was written.
fn put(store: &Store, key: &str, path: &Path, footprint: &mut Footprint) -> Result<()> {
    store.put(key, bucket_or_folder_store::map(path)?, None, footprint).with_context(|| format!("putting {key}"))?;
    Ok(fs::remove_file(path)?)
}

#[derive(Default)]
struct Tally {
    bytes: u64,
    packed: usize,
    clips: [usize; 4],
    transcoded: usize,
    dropped: usize,
    held: usize,
    journaled: usize,
    duplicates: usize,
    withheld: usize,
    /// Films only part written before, whose other clips this pass writes.
    resumed: usize,
    left_out: BTreeMap<&'static str, usize>,
    /// Of a plan: the films a probe finds 20 s or longer, the clips the cuts would make about, and
    /// each codec and pixel format.
    long: usize,
    estimated_clips: usize,
    formats: BTreeMap<String, usize>,
}

impl Tally {
    fn add(&mut self, other: &Tally) {
        self.bytes += other.bytes;
        self.packed += other.packed;
        (0..4).for_each(|at| self.clips[at] += other.clips[at]);
        self.transcoded += other.transcoded;
        self.dropped += other.dropped;
        self.held += other.held;
        self.journaled += other.journaled;
        self.duplicates += other.duplicates;
        self.withheld += other.withheld;
        self.resumed += other.resumed;
        other.left_out.iter().for_each(|(reason, count)| *self.left_out.entry(reason).or_default() += count);
        self.long += other.long;
        self.estimated_clips += other.estimated_clips;
        other.formats.iter().for_each(|(format, count)| *self.formats.entry(format.clone()).or_default() += count);
    }
}

/// A film whose clips wait in open shards: the bits of the subsets whose open shards hold them, and
/// of those whose complete shards do.
struct Waiting {
    at: usize,
    digest: [u8; 32],
    clips: usize,
    open: u8,
    done: u8,
}

/// What a worker owns across films: its buffer, its folder in scratch, the clips it has cut, and
/// what it read and wrote.
struct ClipWorker {
    buffer: Vec<u8>,
    folder: PathBuf,
    /// A path in `folder`, reused for each file there.
    path: PathBuf,
    /// The input ffmpeg reads the current film from.
    input: String,
    /// The current film's clips as `name,start,end` lines, as the segment muxer lists them.
    listing: String,
    /// The extent of each clip in `listing`.
    extents: Vec<StoredExtent>,
    /// The texts already in the current clip's list, so that each goes in once.
    chosen: Vec<Range<usize>>,
    subsets: [Subset; 4],
    waiting: Vec<Waiting>,
    lines: String,
    /// Opened only by a pass that cuts.
    journal: Option<File>,
    /// The SHA-256 of every film of the current group taken to pack.
    claimed: HashSet<[u8; 32]>,
    tally: Tally,
    footprint: Footprint,
    failures: Vec<anyhow::Error>,
    /// Whether the current film has a sound track, which its clips are cut without.
    film_has_sound: bool,
}

impl ClipWorker {
    /// The worker of this place among the run's, whose shards of a shelf start at its place after
    /// the last held.
    fn new(run: &Run, folder: PathBuf, place: usize) -> Result<Self> {
        let journal = match run.depth {
            Depth::Probe => None,
            Depth::Cut => Some(OpenOptions::new().create(true).append(true).open(&run.inventory.journal_path)?),
        };
        Ok(Self {
            buffer: vec![0; BUFFER_BYTES],
            path: folder.clone(),
            folder,
            input: String::new(),
            listing: String::new(),
            extents: Vec::new(),
            chosen: Vec::new(),
            subsets: [0, 1, 2, 3].map(|shelf| Subset::new(shelf, run.inventory.numbers[shelf] + place)),
            waiting: Vec::new(),
            lines: String::new(),
            journal,
            claimed: HashSet::new(),
            tally: Tally::default(),
            footprint: Footprint::start(),
            failures: Vec::new(),
            film_has_sound: false,
        })
    }

    fn file_in_folder(&mut self, name: &str) -> &Path {
        self.path.clone_from(&self.folder);
        self.path.push(name);
        &self.path
    }

    /// Reads a film once in the worker's buffer for its SHA-256, and names the input ffmpeg reads.
    fn digest(&mut self, run: &Run, film: &Film) -> Result<[u8; 32]> {
        let films = &run.inventory.films;
        self.input.clear();
        let (path, bytes) = match &film.location {
            Location::File(path) => (films.text(path), 0..u64::MAX),
            Location::Member { archive, bytes } => (films.text(archive), bytes.clone()),
        };
        let mut file = File::open(path).with_context(|| path.to_string())?;
        match &film.location {
            Location::File(_) => self.input.push_str(path),
            Location::Member { .. } => {
                file.seek(SeekFrom::Start(bytes.start))?;
                write!(self.input, "subfile,,start,{},end,{},,:{path}", bytes.start, bytes.end)?;
            }
        }
        let mut film_bytes = file.take(bytes.end - bytes.start);
        self.buffer.resize(BUFFER_BYTES, 0);
        let mut state = sz::SHA256::new();
        let mut total = 0;
        loop {
            let read = film_bytes.read(&mut self.buffer)?;
            if read == 0 {
                break;
            }
            state.update(&self.buffer[..read]);
            total += read as u64;
        }
        if let Location::Member { .. } = film.location {
            ensure!(total == bytes.end - bytes.start, "{path} ends inside the film");
        }
        self.footprint.read += total;
        self.tally.bytes += total;
        Ok(state.digest())
    }

    /// Cuts the film at `input` into clips, listed in `listing`, transcoding it first if it must.
    fn cut(&mut self) -> Result<()> {
        let mut found = probe(&self.input)?;
        // Read before the cut, which leaves the sound track out of every clip.
        self.film_has_sound = has_sound(&self.input)?;
        if found.needs_transcoding() {
            let target =
                self.file_in_folder("transcoded.mp4").to_str().context("the scratch is not UTF-8")?.to_string();
            let range = found.kept_range();
            let scale = format!("scale=trunc(iw/2)*2:trunc(ih/2)*2:out_range={range},format=yuv420p");
            let mut command = Command::new("ffmpeg");
            command.args(["-v", "error", "-y"]).args(TOOL_THREADS).args(["-fflags", "+genpts", "-i"]).arg(&self.input);
            command.args(["-map", "0:v:0", "-an", "-sn", "-dn", "-filter_threads", "1", "-vf", &scale]);
            command.args(["-force_key_frames", "expr:gte(t,n_forced*2)", "-color_range", range]).args(X264);
            run_tool(command.args(TOOL_THREADS).arg(&target))?;
            self.tally.transcoded += 1;
            self.input = target;
            found = probe(&self.input)?;
        }
        if !found.is_demuxable() {
            return Err(Refusal(format!("codec {} is outside video_codec_t", found.codec)).into());
        }
        let mut command = Command::new("ffmpeg");
        command.args(["-v", "error", "-y"]).args(TOOL_THREADS).args(["-fflags", "+genpts", "-i"]).arg(&self.input);
        command.args(["-map", "0:v:0", "-an", "-sn", "-dn", "-c", "copy"]);
        self.listing.clear();
        if found.seconds < WHOLE_BELOW_SECONDS {
            run_tool(command.args(["-f", "mp4"]).arg(self.file_in_folder("whole.mp4")))?;
            write!(self.listing, "whole.mp4,0,{}", found.seconds)?;
            return Ok(());
        }
        command.args(["-f", "segment", "-segment_time", CLIP_SECONDS, "-reset_timestamps", "1"]);
        command.args(["-segment_format", "mp4", "-segment_list"]).arg(self.file_in_folder("clips.csv"));
        run_tool(command.args(["-segment_list_type", "csv"]).arg(self.file_in_folder("clip-%05d.mp4")))?;
        File::open(self.file_in_folder("clips.csv"))?.read_to_string(&mut self.listing)?;
        Ok(())
    }

    /// Probes the film at `input` and counts what a cut would make of it.
    fn estimate(&mut self) -> Result<()> {
        let found = probe(&self.input)?;
        self.tally.transcoded += usize::from(found.needs_transcoding());
        self.lines.clear();
        write!(self.lines, "{} {}", found.codec, found.pixels)?;
        match self.tally.formats.get_mut(self.lines.as_str()) {
            Some(count) => *count += 1,
            None => _ = self.tally.formats.insert(self.lines.clone(), 1),
        }
        if found.seconds < WHOLE_BELOW_SECONDS {
            self.tally.estimated_clips += 1;
        } else {
            self.tally.long += 1;
            self.tally.estimated_clips += (found.seconds / 10.0).ceil() as usize;
        }
        Ok(())
    }

    /// Appends the clips in `listing` to the subsets of a split, but for the subsets `done` already
    /// holds, and returns how many it appended and the bits of the subsets it appended to.
    fn add_clips(
        &mut self,
        run: &Run,
        film: &Film,
        split: usize,
        done: u8,
        digest: &[u8; 32],
        source: &Uuid,
    ) -> Result<(usize, u8)> {
        let films = &run.inventory.films;
        let listing = std::mem::take(&mut self.listing);
        let mut extents = std::mem::take(&mut self.extents);
        extents.clear();
        // Every clip is probed first, as one that is refused drops its film, whose other clips may
        // then be in no open shard.
        for line in listing.lines() {
            let clip = self.file_in_folder(line.split(',').next().unwrap_or_default());
            extents.push(probe_extent(clip.to_str().context("the clip's path is not UTF-8")?)?);
        }
        let (mut clips, mut open) = (0, 0);
        for (line, extent) in listing.lines().zip(&extents) {
            let mut fields = line.split(',');
            let (Some(name), Some(start), Some(end)) = (fields.next(), fields.next(), fields.next()) else {
                bail!("the segment muxer listed {line:?}");
            };
            let (start, end): (f64, f64) = (start.parse()?, end.parse()?);
            choose(films, film, Role::Caption, start..end, &mut self.chosen);
            let index = 2 * split + usize::from(self.chosen.is_empty());
            if done & 1 << index != 0 {
                continue;
            }
            self.file_in_folder(name);
            self.buffer.clear();
            File::open(&self.path)?.read_to_end(&mut self.buffer)?;
            self.footprint.read += self.buffer.len() as u64;
            let mut digits = [0; 20];
            let start_milliseconds = decimal((start * 1000.0).round() as u64, &mut digits);
            let item = uuid("clip", &[digest, &[0], start_milliseconds]);

            let subset = &mut self.subsets[index];
            let columns = &mut subset.columns;
            self.chosen.iter().for_each(|text| columns.captions.values().append_value(films.text(text)));
            columns.captions.append(true);
            choose(films, film, Role::Grounding, start..end, &mut self.chosen);
            self.chosen.iter().for_each(|text| columns.grounding.values().append_value(films.text(text)));
            columns.grounding.append(true);
            columns.mp4.append_value(&self.buffer);
            columns.video_id.append_value(films.text(&film.video_id));
            columns.corpus.append_value(run.inventory.set.reader.corpus);
            columns.category.append_value(films.text(&film.category));
            columns.start_time.append_value(start);
            columns.end_time.append_value(end);
            columns.stored_width.append_option(extent.width);
            columns.stored_height.append_option(extent.height);
            columns.stored_frames.append_option(extent.frames);
            columns.stored_seconds.append_value(extent.seconds);
            columns.film_has_sound.append_value(self.film_has_sound);
            columns.item.append_value(item)?;
            columns.source.append_value(source)?;
            subset.buffered += self.buffer.len();
            self.tally.clips[subset.shelf] += 1;
            if subset.buffered >= ROW_GROUP_BYTES {
                subset.flush(run)?;
            }
            (clips, open) = (clips + 1, open | 1 << index);
        }
        (self.listing, self.extents) = (listing, extents);
        Ok((clips, open))
    }

    fn record(&mut self, run: &Run, at: usize, digest: &[u8; 32], outcome: fmt::Arguments) -> Result<()> {
        digest.iter().try_for_each(|byte| write!(self.lines, "{byte:02x}"))?;
        let video_id = run.inventory.films.text(&run.inventory.films.listed[at].video_id);
        writeln!(self.lines, "\t{video_id}\t{outcome}")?;
        Ok(())
    }

    /// Journals at once a film whose clips wait in no open shard, when the pass cuts.
    fn record_now(&mut self, run: &Run, at: usize, digest: &[u8; 32], outcome: fmt::Arguments) -> Result<()> {
        self.lines.clear();
        self.record(run, at, digest, outcome)?;
        self.write_journal()
    }

    fn write_journal(&mut self) -> Result<()> {
        if let Some(journal) = &mut self.journal {
            journal.write_all(self.lines.as_bytes())?;
            self.footprint.written += self.lines.len() as u64;
        }
        Ok(())
    }

    fn pack(&mut self, run: &Run, at: usize) -> Result<()> {
        let inventory = run.inventory;
        let film = &inventory.films.listed[at];
        let video_id = inventory.films.text(&film.video_id);
        let resumable = inventory.journal.partial.contains(video_id.as_bytes());
        if !resumable && inventory.held.contains(video_id.as_bytes()) {
            self.tally.held += 1;
            return Ok(());
        }
        if run.depth == Depth::Cut {
            run.ensure_free()?;
        }
        let digest = self.digest(run, film)?;
        let (mut done, mut finished, mut other) = (0, false, None);
        for (journaled, part) in inventory.journal.lines_of(&digest) {
            match (journaled == video_id, part) {
                (true, Some(subsets)) => done |= subsets,
                (true, None) => finished = true,
                (false, _) => other = other.or(Some(journaled)),
            }
        }
        if finished {
            self.tally.journaled += 1;
            return Ok(());
        }
        if let Some(reason) = film.left_out {
            *self.tally.left_out.entry(reason).or_default() += 1;
            return self.record_now(run, at, &digest, format_args!("left out: {reason}"));
        }
        let first_claim = self.claimed.insert(digest);
        if done == 0 && (other.is_some() || !first_claim) {
            self.tally.duplicates += 1;
            let original = other.unwrap_or("a film of this pass");
            return self.record_now(run, at, &digest, format_args!("duplicate of {original}"));
        }
        let source = uuid("file", &[&digest]);
        self.tally.resumed += usize::from(done != 0);
        let split = usize::from(inventory.withheld.contains(video_id.as_bytes()));
        self.tally.withheld += split;
        let outcome = match run.depth {
            Depth::Probe => self.estimate().map(|()| (0, 0)),
            Depth::Cut => {
                fs::create_dir_all(&self.folder)?;
                let cut = self.cut().and_then(|()| self.add_clips(run, film, split, done, &digest, &source));
                fs::remove_dir_all(&self.folder)?;
                cut
            }
        };
        match outcome {
            Ok((clips, open)) => {
                self.tally.packed += 1;
                match (run.depth, open) {
                    (Depth::Probe, _) => {}
                    (Depth::Cut, 0) => self.record_now(run, at, &digest, format_args!("{clips} clips"))?,
                    (Depth::Cut, _) => self.waiting.push(Waiting { at, digest, clips, open, done }),
                }
            }
            Err(error) => {
                let refusal = error.downcast::<Refusal>()?;
                println!("{video_id}\tdropped\t{refusal}");
                self.tally.dropped += 1;
                self.record_now(run, at, &digest, format_args!("dropped: {refusal}"))?;
            }
        }
        for index in 0..self.subsets.len() {
            if self.subsets[index].is_full(run.shard_bytes) {
                self.close_subset(run, index)?;
            }
        }
        Ok(())
    }

    /// Completes one subset's open shard, then journals each film whose clips it holds: as packed
    /// once no open shard holds any of them, and else as the part done.
    fn close_subset(&mut self, run: &Run, index: usize) -> Result<()> {
        self.subsets[index].close(run, &mut self.footprint)?;
        let mut waiting = std::mem::take(&mut self.waiting);
        self.lines.clear();
        for film in waiting.iter_mut().filter(|film| film.open & 1 << index != 0) {
            (film.open, film.done) = (film.open & !(1 << index), film.done | 1 << index);
            match film.open {
                0 => self.record(run, film.at, &film.digest, format_args!("{} clips", film.clips))?,
                _ => self.record(run, film.at, &film.digest, format_args!("part {}", film.done))?,
            }
        }
        waiting.retain(|film| film.open != 0);
        self.waiting = waiting;
        self.write_journal()
    }

    /// Completes every open shard, and journals the films whose clips they hold.
    fn close(&mut self, run: &Run) -> Result<()> {
        (0..self.subsets.len()).try_for_each(|index| self.close_subset(run, index))
    }
}

/// Puts the texts of the film's spans in `role` that overlap `seconds` into `chosen`, each once.
fn choose(films: &Films, film: &Film, role: Role, seconds: Range<f64>, chosen: &mut Vec<Range<usize>>) {
    chosen.clear();
    for span in &films.spans[film.spans.clone()] {
        let overlaps = span.role == role && span.seconds.start < seconds.end && span.seconds.end > seconds.start;
        if overlaps && !chosen.iter().any(|text| films.text(text) == films.text(&span.text)) {
            chosen.push(span.text.clone());
        }
    }
}

/// Clears what a stopped write left in `--output`: a pending shard is removed, and a complete one
/// is put into the store, unless the store already holds it whole. Returns how many were put.
fn clear_leftovers(inventory: &Inventory, home: &Home, footprint: &mut Footprint) -> Result<usize> {
    let mut put_shards = 0;
    for split in SPLITS {
        let folder = inventory.local.join(split);
        if !folder.exists() {
            continue;
        }
        for entry in fs::read_dir(&folder)? {
            let path = entry?.path();
            let name = path.file_name().and_then(|name| name.to_str()).context("a shard's name is not UTF-8")?;
            if name.ends_with(".part") {
                fs::remove_file(&path)?;
            } else if home.delivery == Delivery::Put && name.ends_with(".parquet") {
                let key = format!("{}{split}/{name}", home.root);
                match home.store.find(&key)? {
                    None => {
                        put(&home.store, &key, &path, footprint)?;
                        put_shards += 1;
                        println!("{key}\tleft by a stopped write\tput");
                    }
                    Some(held) if held.size == fs::metadata(&path)?.len() => fs::remove_file(&path)?,
                    Some(_) => bail!("{key} is held with another size than {}", path.display()),
                }
            }
        }
    }
    Ok(put_shards)
}

/// The films in groups of one size, each in the order listed, and the groups in the order of their
/// first film. Only films of one size may hold the same bytes, so one worker takes each group, and
/// the first film of some bytes is the one listed first.
fn groups_by_size(films: &Films) -> Vec<Vec<usize>> {
    let size = |film: &Film| match &film.location {
        Location::File(path) => fs::metadata(films.text(path)).ok().map(|metadata| metadata.len()),
        Location::Member { bytes, .. } => Some(bytes.end - bytes.start),
    };
    let mut sized: Vec<(Option<u64>, usize)> = films.listed.iter().map(size).zip(0..).collect();
    sized.sort_unstable();
    // A film whose size is unknown fails alone, as its read does.
    let same = |one: &(Option<u64>, usize), other: &(Option<u64>, usize)| one.0.is_some() && one.0 == other.0;
    let mut groups: Vec<Vec<usize>> =
        sized.chunk_by(same).map(|group| group.iter().map(|&(_, at)| at).collect()).collect();
    groups.sort_unstable_by_key(|group| group[0]);
    groups
}

fn pass_films(
    pass: &Pass,
    home: &Home,
    depth: Depth,
    shard_bytes: usize,
    pool: &mut fu::ThreadPool,
    footprint: &mut Footprint,
) -> Result<usize> {
    let mut inventory = Inventory::new(pass, home, footprint)?;
    if depth == Depth::Cut {
        if clear_leftovers(&inventory, home, footprint)? > 0 {
            (inventory.held, inventory.shards, inventory.numbers) = (Keys::default(), 0, [0; 4]);
            inventory.unread.clear();
            inventory.read_shards(home, footprint)?;
        }
        fs::create_dir_all(&inventory.local)?;
        fs::create_dir_all(&pass.state)?;
        fs::create_dir_all(&pass.scratch)?;
    }
    let dataset = inventory.set.folder;
    let volume = CString::new(inventory.local.as_os_str().as_bytes())?;
    let run = Run {
        inventory: &inventory,
        home,
        depth,
        shard_bytes,
        schema: schema(),
        workers: pool.threads_count(),
        volume,
        keep_free: pass.keep_free * 1_000_000_000,
    };
    if depth == Depth::Cut {
        run.ensure_free()?;
    }
    let scratch = match depth {
        Depth::Probe => pass.scratch.clone(),
        Depth::Cut => fs::canonicalize(&pass.scratch)?,
    };
    let mut workers = (0..run.workers)
        .map(|index| ClipWorker::new(&run, scratch.join(format!("{dataset}-worker-{index:03}")), index))
        .collect::<Result<Vec<_>>>()?;
    let groups = groups_by_size(&inventory.films);
    let indices = fu::ParallelRange::new(0..groups.len());
    fu::fold_with_scratch(pool, indices, fu::DynamicScheduler, &mut workers, |worker, group, _, _| {
        worker.claimed.clear();
        for &at in &groups[group] {
            // A worker that failed stops taking films, as its open shards may hold part of one.
            if worker.failures.is_empty()
                && let Err(error) = worker.pack(&run, at)
            {
                let video_id = inventory.films.text(&inventory.films.listed[at].video_id);
                worker.failures.push(error.context(video_id.to_string()));
            }
        }
    })?;
    // A failed worker's shards stay pending, so its films are cut again by the next run.
    fu::for_each_task_mut(pool, &mut workers, |worker, _, _| {
        if worker.failures.is_empty()
            && let Err(error) = worker.close(&run)
        {
            worker.failures.push(error);
        }
    })?;
    let mut tally = Tally::default();
    let mut failed = 0;
    for worker in &workers {
        tally.add(&worker.tally);
        footprint.add(&worker.footprint);
        worker.failures.iter().for_each(|error| eprintln!("failed\t{error:#}"));
        failed += worker.failures.len();
    }
    let films = inventory.films.count();
    println!("{dataset}: {films} films listed, {} bytes read of the films taken", tally.bytes);
    print!(
        "{dataset}: {} held by {}, {} journaled, {} duplicates",
        tally.held, HELD_COLUMN, tally.journaled, tally.duplicates
    );
    tally.left_out.iter().for_each(|(reason, count)| print!(", {count} left out with {reason}"));
    println!(", {} withheld into test, {} resumed, {failed} failed", tally.withheld, tally.resumed);
    let sample =
        inventory.held.keys.first().map(|(_, key)| String::from_utf8_lossy(&inventory.held.bytes[key.clone()]));
    print!("{dataset}: {} shards hold {} keys such as {sample:?}", inventory.shards, inventory.held.keys.len());
    print!(", {} shards without {HELD_COLUMN}:", inventory.unread.len());
    inventory.unread.iter().for_each(|key| print!(" {key}"));
    println!();
    match depth {
        Depth::Probe => {
            let share = 100.0 * tally.transcoded as f64 / tally.packed.max(1) as f64;
            println!(
                "{dataset}: {} films to cut, {} need transcoding ({share:.2}%), {} refused by ffprobe",
                tally.packed, tally.transcoded, tally.dropped
            );
            print!("{dataset}: formats");
            tally.formats.iter().for_each(|(format, count)| print!(" {format} {count};"));
            println!();
            let shards = usize::try_from(tally.bytes)?.div_ceil(SHARD_BYTES);
            println!(
                "{dataset}: about {} clips, {} films of 20 s or more cut, about {shards} shards of 1 GiB",
                tally.estimated_clips, tally.long
            );
            print!("{dataset}: next");
            for (shelf, number) in inventory.shelves.iter().zip(inventory.numbers) {
                print!(" {}/{}-{number:05}", shelf.split, shelf.name);
            }
            println!();
        }
        Depth::Cut => {
            print!("{dataset}: {} films packed into clips", tally.packed);
            for (shelf, count) in inventory.shelves.iter().zip(tally.clips) {
                print!(", {count} {}/{}", shelf.split, shelf.name);
            }
            println!("; {} transcoded, {} dropped", tally.transcoded, tally.dropped);
        }
    }
    Ok(failed)
}

/// Rewrites the shards `<prefix>-NNNNN.parquet` under `shard_bytes` into as few as their sizes
/// allow, each group of consecutive keys into one new shard numbered after the last. Each group's
/// shards are deleted only once the new one is put as a new object and read back, and only while
/// each is the object listed. Returns how many shards were replaced.
fn merge(store: &Store, prefix: &str, scratch: &Path, shard_bytes: u64, footprint: &mut Footprint) -> Result<usize> {
    if scratch.exists() {
        for entry in fs::read_dir(scratch)? {
            let path = entry?.path();
            if path.extension().is_some_and(|extension| extension == "sources") {
                resume_merge(store, &path.with_extension("parquet"), footprint)?;
            }
        }
        // A merged shard without its list of sources never reached the store.
        for entry in fs::read_dir(scratch)? {
            let path = entry?.path();
            if path.extension().is_some_and(|extension| extension == "parquet") {
                fs::remove_file(path)?;
            }
        }
    }
    let number = |object: &Object| -> Option<usize> {
        object.key.strip_prefix(prefix)?.strip_prefix('-')?.strip_suffix(".parquet")?.parse().ok()
    };
    let shards: Vec<_> =
        store.list(prefix)?.into_iter().filter_map(|object| Some((number(&object)?, object))).collect();
    let mut next = shards.iter().map(|(number, _)| number + 1).max().unwrap_or(0);
    let small: Vec<_> = shards.iter().map(|(_, object)| object).filter(|object| object.size < shard_bytes).collect();
    let (mut first, mut replaced) = (0, 0);
    while first < small.len() {
        let (mut last, mut bytes) = (first, small[first].size);
        while last + 1 < small.len() && bytes + small[last + 1].size <= shard_bytes {
            last += 1;
            bytes += small[last].size;
        }
        if last > first {
            merge_group(store, &small[first..=last], &format!("{prefix}-{next:05}.parquet"), scratch, footprint)?;
            (next, replaced) = (next + 1, replaced + last + 1 - first);
        }
        first = last + 1;
    }
    Ok(replaced)
}

/// Writes the rows of `sources`, in order and with every column that any of them has, into one
/// shard under `key`, then deletes the sources. A column that a source lacks is null in its rows,
/// and where it may not be null the merge fails.
fn merge_group(store: &Store, sources: &[&Object], key: &str, scratch: &Path, footprint: &mut Footprint) -> Result<()> {
    fs::create_dir_all(scratch)?;
    let path = scratch.join(key.rsplit('/').next().context("no name")?);
    let mut schemas = Vec::with_capacity(sources.len());
    for source in sources {
        let read = |range| store.read(source, std::slice::from_ref(&range), footprint);
        let (_, footer, _) = read_footer(source, FOOTER, read).with_context(|| source.key.clone())?;
        let mut schema = footer.schema().as_ref().clone();
        // The merged shard may have columns that a source's own list of them lacks.
        schema.metadata.remove(LISTED_COLUMNS);
        schemas.push(schema);
    }
    let schema = Schema::try_merge(schemas).with_context(|| format!("the shards merged into {key}"))?;
    let schema = Arc::new(schema);
    let mut writer = parquet_and_tar_shards::writer(File::create_new(&path)?, schema.clone(), usize::MAX)?;
    let (mut rows, mut buffered) = (0, 0);
    for source in sources {
        let pieces = store.read(source, std::slice::from_ref(&(0..source.size)), footprint)?;
        let reader = ParquetRecordBatchReaderBuilder::try_new(pieces)?;
        rows += reader.metadata().file_metadata().num_rows();
        for batch in reader.build()? {
            let batch = batch?;
            let column = |field: &Arc<Field>| match batch.column_by_name(field.name()) {
                Some(column) => column.clone(),
                None => new_null_array(field.data_type(), batch.num_rows()),
            };
            let batch = RecordBatch::try_new(schema.clone(), schema.fields().iter().map(column).collect())
                .with_context(|| source.key.clone())?;
            buffered += batch.get_array_memory_size();
            writer.write(&batch)?;
            if buffered >= ROW_GROUP_BYTES {
                writer.flush()?;
                buffered = 0;
            }
        }
    }
    let written = writer.close()?;
    ensure!(
        written.file_metadata().num_rows() == rows,
        "{key} holds {} rows, not {rows}",
        written.file_metadata().num_rows()
    );
    let bytes = bucket_or_folder_store::map(&path)?;
    let mut listed = format!("{key}\n");
    sources.iter().try_for_each(|source| writeln!(listed, "{}\t{}", source.key, source.etag))?;
    bucket_or_folder_store::write_whole(&sources_of(&path), listed.as_bytes())?;
    let end = bytes.slice(bytes.len().saturating_sub(usize::try_from(FOOTER)?)..);
    let stored = store.put(key, bytes, None, footprint).with_context(|| format!("putting {key}"))?;
    store.verify(key, &stored, &end, footprint)?;
    delete_sources(store, &path)?;
    println!(
        "{key}\t{rows} rows\tfrom {} shards, {} to {}",
        sources.len(),
        sources[0].key,
        sources[sources.len() - 1].key
    );
    Ok(())
}

/// The file beside a merged shard in scratch that names its key and the sources it replaces, kept
/// until they are deleted, so that a stopped merge is finished before any other.
fn sources_of(path: &Path) -> PathBuf {
    path.with_extension("sources")
}

/// Deletes the sources a merged shard replaces, each only while it is the object that was merged,
/// then the shard's files in scratch.
fn delete_sources(store: &Store, path: &Path) -> Result<()> {
    let listed = fs::read_to_string(sources_of(path))?;
    let mut lines = listed.lines();
    let key = lines.next().context("no key")?;
    for line in lines {
        let (source, etag) = line.split_once('\t').context("a source has no ETag")?;
        match store.find(source)? {
            Some(object) if object.etag == etag => store.delete(&object)?,
            Some(_) => bail!("{source} changed since it was merged into {key}"),
            None => {}
        }
    }
    fs::remove_file(sources_of(path))?;
    Ok(fs::remove_file(path)?)
}

/// Finishes a merge that stopped: if the store holds the merged shard as it was written, its
/// sources are deleted, and if it never got there, the merge starts over.
fn resume_merge(store: &Store, path: &Path, footprint: &mut Footprint) -> Result<()> {
    let listed = fs::read_to_string(sources_of(path))?;
    let key = listed.lines().next().context("no key")?;
    let bytes = bucket_or_folder_store::map(path)?;
    match store.find(key)? {
        None => {
            fs::remove_file(sources_of(path))?;
            return Ok(fs::remove_file(path)?);
        }
        Some(object) => {
            let tail = object.size.saturating_sub(FOOTER)..object.size;
            let held = store
                .read(&object, std::slice::from_ref(&tail), footprint)?
                .get_bytes(tail.start, usize::try_from(tail.end - tail.start)?)?;
            let same = object.size == bytes.len() as u64 && bytes.ends_with(&held);
            ensure!(same, "{key} is not the shard that {} holds", path.display());
        }
    }
    println!("{key}\tput before a stop\tdeleting the shards it replaces");
    delete_sources(store, path)
}

fn pack_clips(pass: &Pass, depth: Depth) -> Result<()> {
    let mut footprint = Footprint::start();
    let mut pool = worker_pools_and_footprint::spawn(pass.threads)?;
    let failed = FilmSet::find(&pass.set)
        .and_then(|set| Home::of(pass, &set))
        .and_then(|home| pass_films(pass, &home, depth, SHARD_BYTES, &mut pool, &mut footprint));
    footprint.print()?;
    let failed = failed?;
    ensure!(failed == 0, "{failed} films failed, and a rerun takes them again");
    Ok(())
}

fn merge_subset(arguments: &Merge) -> Result<()> {
    let mut footprint = Footprint::start();
    let store = match (&arguments.bucket, &arguments.output) {
        (Some(bucket), _) => Store::bucket(bucket.clone(), arguments.region.clone()),
        (None, Some(output)) => Ok(Store::Folder { input: output.clone(), output: output.clone() }),
        (None, None) => unreachable!("clap requires one"),
    };
    let replaced = store
        .and_then(|store| merge(&store, &arguments.prefix, &arguments.scratch, SHARD_BYTES as u64, &mut footprint));
    footprint.print()?;
    println!("{}: {} shards replaced", arguments.prefix, replaced?);
    Ok(())
}

#[derive(Args)]
struct Extents {
    /// The start of the shards' keys, as `msr-vtt/v4/train`.
    prefix: String,
    /// The bucket that holds them.
    #[arg(long, required_unless_present = "output", conflicts_with = "output")]
    bucket: Option<String>,
    #[arg(long, default_value = "eu-north-1")]
    region: String,
    /// A folder laid out like the bucket that holds them, in place of a bucket.
    #[arg(long)]
    output: Option<PathBuf>,
    /// Where the lists are written, one for each shard.
    #[arg(long)]
    lists: PathBuf,
    /// Where each worker writes the file it probes.
    #[arg(long)]
    scratch: PathBuf,
    /// Workers, each running one ffprobe at a time; by default every core the process may run on.
    #[arg(long)]
    threads: Option<NonZeroUsize>,
}

/// What one worker owns while it lists extents: the file it probes, the rows of the list it
/// writes, and its counts.
struct ExtentWorker {
    probed: PathBuf,
    shards: StringBuilder,
    rows: Int64Builder,
    fingerprints: StringBuilder,
    widths: Int32Builder,
    heights: Int32Builder,
    frames: Int32Builder,
    seconds: Float64Builder,
    listed: usize,
    unread: usize,
    footprint: Footprint,
}

impl ExtentWorker {
    fn new(scratch: &Path, worker: usize) -> Self {
        Self {
            probed: scratch.join(format!("probed-{worker:03}")),
            shards: StringBuilder::new(),
            rows: Int64Builder::new(),
            fingerprints: StringBuilder::new(),
            widths: Int32Builder::new(),
            heights: Int32Builder::new(),
            frames: Int32Builder::new(),
            seconds: Float64Builder::new(),
            listed: 0,
            unread: 0,
            footprint: Footprint::start(),
        }
    }

    /// Lists the extent of every clip or recording of one shard, in the shape that
    /// `rewrite_bucket_shards write --new-columns` takes.
    fn list_shard(&mut self, store: &Store, shard: &Object, lists: &Path) -> Result<()> {
        let pieces = store.read(shard, std::slice::from_ref(&(0..shard.size)), &mut self.footprint)?;
        let reader = ParquetRecordBatchReaderBuilder::try_new(pieces.clone())?;
        let count = usize::try_from(reader.metadata().file_metadata().num_rows())?;
        let places: Vec<usize> = (0..count).collect();
        let fingerprints = row_keys_and_fingerprints::fingerprint_rows_of(reader, &places)?;
        let reader = ParquetRecordBatchReaderBuilder::try_new(pieces)?;
        let media = ["mp4", "audio"].into_iter().find(|name| reader.schema().column_with_name(name).is_some());
        let media = media.with_context(|| format!("{} holds neither clips nor recordings", shard.key))?;
        let mask = ProjectionMask::columns(reader.parquet_schema(), [media]);
        let mut row = 0;
        for batch in reader.with_projection(mask).with_batch_size(64).build()? {
            let batch = batch?;
            let files = match batch[media].data_type() {
                DataType::Struct(_) => batch[media].as_struct().column_by_name("bytes").context("no bytes")?.clone(),
                _ => batch[media].clone(),
            };
            let files = cast(&files, &DataType::LargeBinary)?;
            for file in files.as_binary::<i64>() {
                let mut extent = None;
                if let Some(file) = file {
                    fs::write(&self.probed, file)?;
                    match probe_extent(self.probed.to_str().context("the scratch is not UTF-8")?) {
                        Ok(read) => extent = Some(read),
                        Err(error) => drop(error.downcast::<Refusal>()?),
                    }
                }
                self.unread += usize::from(extent.is_none());
                self.shards.append_value(&shard.key);
                self.rows.append_value(i64::try_from(row)?);
                self.fingerprints.append_value(&fingerprints[&row].fingerprint);
                self.widths.append_option(extent.as_ref().and_then(|extent| extent.width));
                self.heights.append_option(extent.as_ref().and_then(|extent| extent.height));
                self.frames.append_option(extent.as_ref().and_then(|extent| extent.frames));
                self.seconds.append_option(extent.as_ref().map(|extent| extent.seconds));
                (row, self.listed) = (row + 1, self.listed + 1);
            }
        }
        let columns: [(&str, ArrayRef); 7] = [
            ("shard", Arc::new(self.shards.finish())),
            ("row", Arc::new(self.rows.finish())),
            ("row_sha256", Arc::new(self.fingerprints.finish())),
            ("stored_width", Arc::new(self.widths.finish())),
            ("stored_height", Arc::new(self.heights.finish())),
            ("stored_frames", Arc::new(self.frames.finish())),
            ("stored_seconds", Arc::new(self.seconds.finish())),
        ];
        let batch = RecordBatch::try_from_iter(columns)?;
        let name = shard.key.trim_end_matches(".parquet").replace('/', "-");
        let mut writer = parquet_and_tar_shards::writer(
            File::create(lists.join(format!("{name}.parquet")))?,
            batch.schema(),
            PICTURES_IN_GROUP,
        )?;
        writer.write(&batch)?;
        writer.close()?;
        Ok(())
    }
}

fn list_extents(arguments: &Extents, pool: &mut fu::ThreadPool) -> Result<()> {
    let store = match (&arguments.bucket, &arguments.output) {
        (Some(bucket), _) => Store::bucket(bucket.clone(), arguments.region.clone())?,
        (None, Some(output)) => Store::Folder { input: output.clone(), output: output.clone() },
        (None, None) => unreachable!("clap requires one"),
    };
    let store = store.shared_by(pool.threads_count());
    fs::create_dir_all(&arguments.lists)?;
    fs::create_dir_all(&arguments.scratch)?;
    // Only shards that can enter a batch get columns, as `rewrite_bucket_shards` writes only those.
    let is_listed = |shard: &Object| {
        let name = shard.key.rsplit('/').next().unwrap_or_default();
        name.ends_with(".parquet") && !name.starts_with("frozen") && !name.starts_with("excluded")
    };
    let shards: Vec<Object> = store.list(&arguments.prefix)?.into_iter().filter(is_listed).collect();
    ensure!(!shards.is_empty(), "no shard under {}", arguments.prefix);
    let mut workers: Vec<ExtentWorker> =
        (0..pool.threads_count()).map(|worker| ExtentWorker::new(&arguments.scratch, worker)).collect();
    try_fold(pool, shards.len(), &mut workers, |worker, at| {
        worker.list_shard(&store, &shards[at], &arguments.lists).with_context(|| shards[at].key.clone())
    })?;
    let mut footprint = Footprint::start();
    workers.iter().for_each(|worker| footprint.add(&worker.footprint));
    let (listed, unread) =
        workers.iter().fold((0, 0), |(listed, unread), worker| (listed + worker.listed, unread + worker.unread));
    println!("{}: {listed} rows listed in {} shards, {unread} of them not read", arguments.prefix, shards.len());
    footprint.print()
}

const PAIRS_IN_SHARD: usize = 250_000;

#[derive(Args)]
struct Pairs {
    /// The sets to build, each into `<output>/<set>/<release>/train`
    #[arg(required = true)]
    sets: Vec<String>,
    /// Folder of the downloaded sources, each named `<owner>--<name>`
    #[arg(long)]
    sources: PathBuf,
    #[arg(long)]
    output: PathBuf,
    /// Folder that Stack Overflow's questions and answers spill into until they are paired
    #[arg(long)]
    scratch: Option<PathBuf>,
    /// Draws at most this many pairs, which every worker holds up to twice
    #[arg(long, default_value = "2000000")]
    limit: NonZeroUsize,
    /// Draws every pair, reading the source this many times, each for another part of them
    #[arg(long, conflicts_with = "limit", value_parser = clap::value_parser!(u64).range(1..))]
    parts: Option<u64>,
}

fn build_drawn(
    arguments: &Pairs,
    set: &Set,
    columns: [&str; 2],
    download: &Path,
    read: ReadPairs,
    pool: &mut fu::ThreadPool,
) -> Result<(usize, usize)> {
    let (mut offered, mut written, mut shards) = (0, 0, 0);
    let (limit, parts) = arguments.parts.map_or((arguments.limit.get(), 1), |parts| (usize::MAX, parts));
    for part in 0..parts {
        let draw = || Draw::new(limit, part, parts);
        let mut draws: Vec<Draw> = (0..pool.threads_count()).map(|_| draw()).collect();
        read(download, &mut draws, pool)?;
        offered = draws.iter().map(|draw| draw.offered).sum();
        if part == 0 {
            let refused: usize = draws.iter().map(|draw| draw.refused).sum();
            println!("{}: {refused} of {offered} pairs are too short or hold one text twice", set.name);
        }
        let kept = Draw::finish(draws);
        write_drawn_pairs(&arguments.output, set.folder, columns, &kept, shards, pool)?;
        written += kept.pairs.len();
        shards += kept.pairs.len().div_ceil(PAIRS_IN_SHARD);
    }
    Ok((offered, written))
}

fn write_drawn_pairs(
    output: &Path,
    set: &str,
    [anchor, positive]: [&str; 2],
    kept: &Kept,
    first_shard: usize,
    pool: &mut fu::ThreadPool,
) -> Result<()> {
    let folder = parquet_and_tar_shards::train_folder(output, set, "v4")?;
    let by_shard: Vec<&[Pair]> = kept.pairs.chunks(PAIRS_IN_SHARD).collect();
    try_for_each(pool, by_shard.len(), |shard| {
        let pairs = by_shard[shard];
        let anchors = StringArray::from_iter_values(pairs.iter().map(|pair| kept.anchor(pair)));
        let positives = StringArray::from_iter_values(pairs.iter().map(|pair| kept.positive(pair)));
        let columns =
            [(anchor, Arc::new(anchors) as ArrayRef, true), (positive, Arc::new(positives) as ArrayRef, true)];
        let batch = RecordBatch::try_from_iter_with_nullable(columns)?;
        let file = File::create_new(folder.join(format!("all-{:05}.parquet", first_shard + shard)))?;
        let mut writer = parquet_and_tar_shards::writer(file, batch.schema(), PAIRS_IN_GROUP)?;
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

fn pack_pairs(arguments: &Pairs, pool: &mut fu::ThreadPool) -> Result<()> {
    let Pairs { sources, output, scratch, .. } = arguments;
    for set in &arguments.sets {
        let start = Instant::now();
        let (dataset, found) = find_set(set)?;
        let download = dataset.download_folder(sources);
        let folders = Folders { download: &download, output, scratch: scratch.as_deref() };
        let (read, written) = match found.reader {
            Reader::Pairs { columns, read } => build_drawn(arguments, found, columns, &download, read, pool),
            Reader::Shards(write) => write(&folders, pool),
            Reader::Pictures { .. } | Reader::Films(_) => bail!("{set} holds no pairs of texts"),
        }
        .with_context(|| set.clone())?;
        println!(
            "{set}: {read} rows read, {written} written, {} bytes, {:.0} s, peak memory {}",
            bytes_under(&arguments.output.join(set))?,
            start.elapsed().as_secs_f64(),
            worker_pools_and_footprint::peak_memory()?
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use arrow::array::{Array, ListArray};
    use arrow::datatypes::{Float64Type, Int32Type, Int64Type};

    use corpus_tools::library::downloads_and_row_readers::{PictureMetadata, image};
    use turbojpeg::{Compressor, Decompressor, Subsamp};

    use super::*;

    pub(super) fn pool(threads: usize) -> fu::ThreadPool {
        worker_pools_and_footprint::spawn(NonZeroUsize::new(threads)).unwrap()
    }

    fn labeled(label: (&'static str, &'static str)) -> PictureMetadata {
        PictureMetadata {
            split: "train",
            collection: None,
            license: "CC0",
            labels: BTreeSet::from([label]),
            address: None,
            caption: None,
            published_sha256: None,
        }
    }

    /// The most pixels the tests store a picture in.
    const PIXELS: usize = 2_000_000;

    /// Three pictures, the second one progressive and the last one larger than is stored, each with
    /// its labels.
    fn picture_files() -> Vec<(Vec<u8>, (&'static str, &'static str))> {
        let labels = [("smoke_visible", "smoke"), ("flame_visible", "flame"), ("smoke_visible", "smoke")];
        let sides = [[16, 16], [40, 24], [2000, 1500]];
        let file = |[width, height]: [usize; 2]| {
            let pixels: Vec<u8> = (0..3 * width * height).map(|at| (at * at / 7) as u8).collect();
            let mut encoder = Compressor::new().unwrap();
            encoder.set_quality(95).unwrap();
            encoder.set_subsamp(Subsamp::None).unwrap();
            encoder.set_progressive(width == 40).unwrap();
            encoder.compress_to_vec(image(pixels.as_slice(), [width, height])).unwrap()
        };
        sides.into_iter().map(file).zip(labels).collect()
    }

    fn packed(files: &[(Vec<u8>, (&'static str, &'static str))]) -> (tempfile::TempDir, PathBuf) {
        let mut worker = PictureWorker::new().unwrap();
        files.iter().try_for_each(|(file, label)| worker.offer(file, PIXELS, labeled(*label))).unwrap();
        worker.offer(b"no picture", PIXELS, labeled(files[0].1)).unwrap();
        assert_eq!(worker.refused, 1);
        let output = tempfile::tempdir().unwrap();
        write_pictures(output.path(), "set", "hazard", vec![worker], &mut pool(2), &mut Footprint::start()).unwrap();
        let path = output.path().join("set/v4/train/all-00000.parquet");
        (output, path)
    }

    #[test]
    fn a_picture_after_one_cut_inside_its_header_is_packed() {
        let mut worker = PictureWorker::new().unwrap();
        let (file, label) = &picture_files()[0];
        worker.offer(&file[..300], PIXELS, labeled(*label)).unwrap();
        worker.offer(file, PIXELS, labeled(*label)).unwrap();
        assert_eq!((worker.refused, worker.pictures.len()), (1, 1));
        // A fetch may have shrunk the file, so the size its source names is the original one.
        worker.offer_of_shape(file, [1600, 1600], PIXELS, labeled(*label)).unwrap();
        assert_eq!((worker.pictures[1].original, worker.pictures[1].stored), ([1600, 1600], [16, 16]));
        worker.offer_of_shape(&file[..300], [1600, 1600], PIXELS, labeled(*label)).unwrap();
        assert_eq!((worker.misshapen, worker.pictures[1].original), (0, [1600, 1600]));
    }

    #[test]
    fn a_picture_lies_where_its_row_says() {
        let files = picture_files();
        let (_output, path) = packed(&files);
        let batch = read(&path);
        let column = |name: &str| batch[name].as_primitive::<Int64Type>().values().to_vec();
        let (offsets, lengths) = (column("tar_byte_offset"), column("tar_byte_length"));
        let padded = |length: i64| (length as usize).next_multiple_of(512) as i64;
        let second = 1024 + padded(lengths[0]);
        assert_eq!(offsets, [512, second, second + padded(lengths[1]) + 512]);

        let tar = fs::read(path.with_extension("tar")).unwrap();
        let keys = batch["key"].as_fixed_size_binary();
        let mut sides = Vec::new();
        for (row, entry) in tar::Archive::new(tar.as_slice()).entries().unwrap().enumerate() {
            let entry = entry.unwrap();
            assert_eq!(entry.raw_file_position(), offsets[row] as u64);
            let jpeg = &tar[offsets[row] as usize..][..lengths[row] as usize];
            assert_eq!(keys.value(row), sz::SHA256::hash(jpeg));
            let mut digits = [0; 64];
            parquet_and_tar_shards::write_hex(keys.value(row), &mut digits);
            assert_eq!(entry.path_bytes().as_ref(), [&digits[..], b".jpg"].concat());
            sides.push(turbojpeg::read_header(jpeg).unwrap().width);
            let [shown, absent] = ["class_grounding", "other_class_grounding"]
                .map(|name| batch[name].as_list::<i32>().value(row).as_string::<i32>().value(0).to_string());
            assert_ne!(shown, absent);
        }
        sides.sort();
        // 2,000 by 1,500 is 3 megapixels, shrunk to the 1,632 by 1,224 that hold under 2.
        assert_eq!(sides, [16, 40, 1632]);

        // Named by the files as they came, not as they were encoded again
        let items: BTreeSet<_> = files.iter().map(|(file, _)| uuid("file", &[&sz::SHA256::hash(file)])).collect();
        let named = batch["item"].as_fixed_size_binary().iter().map(|item| Uuid::try_from(item.unwrap()).unwrap());
        assert_eq!(named.collect::<BTreeSet<_>>(), items);
        assert_eq!(&batch["item"], &batch["source"]);
    }

    #[test]
    fn a_picture_is_stored_in_the_bytes_it_had_before() {
        let files = picture_files();
        let (_output, path) = packed(&files);
        let batch = read(&path);
        let tar = fs::read(path.with_extension("tar")).unwrap();
        let items = batch["item"].as_fixed_size_binary();
        let (offsets, lengths) = (
            batch["tar_byte_offset"].as_primitive::<Int64Type>(),
            batch["tar_byte_length"].as_primitive::<Int64Type>(),
        );
        let pixels_of = |jpeg: &[u8]| {
            let mut decoder = Decompressor::new().unwrap();
            let header = decoder.read_header(jpeg).unwrap();
            let mut pixels = vec![0; 3 * header.width * header.height];
            decoder.decompress(jpeg, image(pixels.as_mut_slice(), [header.width, header.height])).unwrap();
            (pixels, header.is_progressive)
        };
        for row in 0..batch.num_rows() {
            let is_row = |(file, _): &&(Vec<u8>, _)| uuid("file", &[&sz::SHA256::hash(file)]) == items.value(row);
            let (file, _) = files.iter().find(is_row).unwrap();
            let stored = &tar[offsets.value(row) as usize..][..lengths.value(row) as usize];
            let ((before, was_progressive), (after, is_progressive)) = (pixels_of(file), pixels_of(stored));
            assert!(!is_progressive);
            let sides =
                ["original_width", "stored_width"].map(|name| batch[name].as_primitive::<Int32Type>().value(row));
            match (sides[0] == sides[1], was_progressive) {
                // One sequential scan stays byte for byte.
                (true, false) => assert_eq!(stored, file.as_slice()),
                // A progressive file keeps every coefficient, so it decodes to the same pixels.
                (true, true) => assert_eq!(after, before),
                (false, _) => assert_eq!(sides, [2000, 1632]),
            }
        }
    }

    #[test]
    fn a_tall_thin_picture_keeps_its_height() {
        let pixels = vec![127; 3 * 4000];
        let file = turbojpeg::compress(image(pixels.as_slice(), [1, 4000]), 90, Subsamp::None).unwrap();
        let mut worker = PictureWorker::new().unwrap();
        worker.offer(&file, PIXELS, labeled(("smoke_visible", "smoke"))).unwrap();
        assert_eq!((worker.pictures[0].original, worker.pictures[0].stored), ([1, 4000], [1, 4000]));
    }

    /// Films `seconds` long of `pixels` and `size`, with a keyframe every `keyframes` seconds and
    /// no B-frames.
    fn film(path: &Path, seconds: u32, size: &str, keyframes: u32, pixels: &str) {
        let source = format!("testsrc=duration={seconds}:size={size}:rate=10");
        let keys = format!("expr:gte(t,n_forced*{keyframes})");
        let mut command = Command::new("ffmpeg");
        command.args(["-v", "error", "-y", "-f", "lavfi", "-i", &source, "-c:v", "libx264", "-pix_fmt", pixels]);
        run_tool(command.args(["-bf", "0", "-sc_threshold", "0", "-force_key_frames", &keys]).arg(path)).unwrap();
    }

    #[test]
    fn a_clip_has_its_frames_and_a_recording_only_its_seconds() {
        let folder = tempfile::tempdir().unwrap();
        let (clip, recording) = (folder.path().join("clip.mp4"), folder.path().join("recording.wav"));
        film(&clip, 3, "64x48", 1, "yuv420p");
        let mut command = Command::new("ffmpeg");
        command.args(["-v", "error", "-y", "-f", "lavfi", "-i", "sine=frequency=440:duration=2"]);
        run_tool(command.arg(&recording)).unwrap();
        let extent = probe_extent(clip.to_str().unwrap()).unwrap();
        assert_eq!((extent.width, extent.height, extent.frames), (Some(64), Some(48), Some(30)));
        assert!((extent.seconds - 3.0).abs() < 0.2);
        assert!(!has_sound(clip.to_str().unwrap()).unwrap());
        let extent = probe_extent(recording.to_str().unwrap()).unwrap();
        assert_eq!((extent.width, extent.height, extent.frames), (None, None, None));
        assert!((extent.seconds - 2.0).abs() < 0.1);
        assert!(has_sound(recording.to_str().unwrap()).unwrap());
    }

    fn pass(root: &Path) -> Pass {
        Pass {
            set: "pe-video-human".into(),
            sources: root.join("download"),
            output: root.join("output"),
            release: "v4".into(),
            state: root.join("state"),
            scratch: root.join("scratch"),
            withhold: None,
            bucket: None,
            region: "eu-north-1".into(),
            threads: NonZeroUsize::new(1),
            keep_free: 0,
        }
    }

    fn write(pass: &Pass, home: &Home) {
        write_shards_of(pass, home, SHARD_BYTES);
    }

    fn write_shards_of(pass: &Pass, home: &Home, shard_bytes: usize) {
        let mut pool = worker_pools_and_footprint::spawn(pass.threads).unwrap();
        assert_eq!(pass_films(pass, home, Depth::Cut, shard_bytes, &mut pool, &mut Footprint::start()).unwrap(), 0);
    }

    /// The store of the tests that put shards: a folder laid out like the release in a bucket.
    fn folder_store(folder: &Path) -> Home {
        Home {
            store: Store::Folder { input: folder.into(), output: folder.into() },
            root: String::new(),
            delivery: Delivery::Put,
        }
    }

    fn names(folder: &Path) -> Vec<String> {
        let names =
            fs::read_dir(folder).map(|entries| entries.map(|entry| entry.unwrap().file_name().into_string().unwrap()));
        let mut names: Vec<_> = names.into_iter().flatten().collect();
        names.sort();
        names
    }

    /// A tar in the layout of PE-Video's human part, of films of one `size`: each film beside its
    /// JSON of four texts, where an empty text is a bare `NaN` and the films of one length and
    /// depth have the same bytes.
    fn pe_video(download: &Path, tar: &str, size: &str, films: &[(u32, u32, &str, &str)]) {
        let part = download.join("train");
        fs::create_dir_all(&part).unwrap();
        let mut tar = tar::Builder::new(File::create(part.join(format!("{tar}.tar"))).unwrap());
        for &(video_id, seconds, pixels, caption) in films {
            let path = download.join(format!("{seconds}-{size}-{pixels}.mp4"));
            if !path.exists() {
                film(&path, seconds, size, 1, pixels);
            }
            let texts = format!(r#""model_caption": "a draft", "description": NaN, "keywords": "test, {video_id} ,""#);
            let metadata = format!(r#"{{"video_id": {video_id}, "human_caption": {caption}, {texts}}}"#);
            let mut header = tar::Header::new_ustar();
            header.set_size(metadata.len() as u64);
            header.set_mode(0o644);
            tar.append_data(&mut header, format!("{video_id}.json"), metadata.as_bytes()).unwrap();
            tar.append_path_with_name(&path, format!("{video_id}.mp4")).unwrap();
        }
        tar.finish().unwrap();
    }

    fn read(path: &Path) -> RecordBatch {
        let reader = ParquetRecordBatchReaderBuilder::try_new(File::open(path).unwrap()).unwrap().build().unwrap();
        let batches: Vec<_> = reader.map(Result::unwrap).collect();
        arrow::compute::concat_batches(&batches[0].schema(), &batches).unwrap()
    }

    fn texts(batch: &RecordBatch, name: &str) -> Vec<Vec<String>> {
        let lists: &ListArray = batch[name].as_list();
        let row = |row| lists.value(row).as_string::<i32>().iter().map(|text| text.unwrap().to_string()).collect();
        (0..lists.len()).map(row).collect()
    }

    fn video_ids(batch: &RecordBatch) -> Vec<&str> {
        batch["video_id"].as_string::<i32>().iter().map(Option::unwrap).collect()
    }

    fn seconds(batch: &RecordBatch, name: &str) -> Vec<f64> {
        batch[name].as_primitive::<Float64Type>().values().to_vec()
    }

    fn bytes<'a>(batch: &'a RecordBatch, name: &str, row: usize) -> &'a [u8] {
        batch[name].as_fixed_size_binary().value(row)
    }

    /// MEVID's row over one film of 25 s with a keyframe every 3 s, timed captions and labels,
    /// whose shards stay in `<root>/output` and whose journal reads as `journal` says.
    fn long_film(root: &Path, journal: Journal) -> (Inventory, Home, PathBuf) {
        let path = root.join("long.mp4");
        if !path.exists() {
            film(&path, 25, "64x48", 3, "yuv420p");
        }
        let mut films = Films::default();
        films.file(&path, "long", "street").unwrap();
        films.span(Role::Caption, 0.0..5.0, "a start");
        films.span(Role::Caption, 13.0..20.0, "a middle");
        films.whole(Role::Grounding, "a camera");
        films.span(Role::Grounding, 22.0..23.0, "a camera");
        films.span(Role::Grounding, 22.0..23.0, "a car");
        let set = FilmSet::find("mevid").unwrap();
        let local = root.join("output/mevid/v4");
        let mut inventory = Inventory {
            shelves: shelves(&set),
            set,
            films,
            local: local.clone(),
            held: Keys::default(),
            shards: 0,
            unread: Vec::new(),
            numbers: [0; 4],
            withheld: Keys::default(),
            journal_path: root.join("journal.tsv"),
            journal,
        };
        let home = Home {
            store: Store::Folder { input: local.clone(), output: local.clone() },
            root: String::new(),
            delivery: Delivery::Keep,
        };
        inventory.read_shards(&home, &mut Footprint::start()).unwrap();
        (inventory, home, path)
    }

    /// A run of one worker over the inventory.
    fn run_of<'a>(inventory: &'a Inventory, home: &'a Home) -> Run<'a> {
        Run {
            inventory,
            home,
            depth: Depth::Cut,
            shard_bytes: SHARD_BYTES,
            schema: schema(),
            workers: 1,
            volume: CString::new(".").unwrap(),
            keep_free: 0,
        }
    }

    #[test]
    fn a_film_with_a_clip_of_no_length_is_refused_before_any_of_its_clips_is_kept() {
        let root = tempfile::tempdir().unwrap();
        let (inventory, home, _) = long_film(root.path(), Journal::default());
        let run = run_of(&inventory, &home);
        film(&root.path().join("whole.mp4"), 3, "64x48", 1, "yuv420p");
        // A bare stream of H.264 has frames and states no length.
        film(&root.path().join("bare.h264"), 3, "64x48", 1, "yuv420p");
        let mut worker = ClipWorker::new(&run, root.path().into(), 0).unwrap();
        worker.listing = "whole.mp4,0,3\nbare.h264,3,6\n".into();
        let error = worker.add_clips(&run, &inventory.films.listed[0], 0, 0, &[0; 32], &[0; 16]).unwrap_err();
        assert!(error.downcast::<Refusal>().unwrap().0.ends_with("bare.h264 states no length"));
        assert!(worker.subsets.iter().all(|subset| subset.columns.mp4.is_empty()));
    }

    /// Packs every film of the inventory with one worker.
    fn pack_all(inventory: &Inventory, home: &Home, scratch: &Path) {
        let run = run_of(inventory, home);
        let mut worker = ClipWorker::new(&run, scratch.into(), 0).unwrap();
        (0..inventory.films.count()).for_each(|at| worker.pack(&run, at).unwrap());
        worker.close(&run).unwrap();
    }

    #[test]
    fn a_long_film_is_cut_at_keyframes_with_the_spans_of_each_clip() {
        let root = tempfile::tempdir().unwrap();
        let (inventory, home, path) = long_film(root.path(), Journal::default());
        pack_all(&inventory, &home, &root.path().join("scratch"));
        let (local, mut footprint) = (inventory.local.clone(), Footprint::start());

        let captioned = read(&local.join("train/captioned-00000.parquet"));
        let uncaptioned = read(&local.join("train/uncaptioned-00000.parquet"));
        // The segment muxer cuts at the first keyframe past each 10 s: clips start at 0, 12 and 21.
        assert_eq!(seconds(&captioned, "start_time"), [0.0, 12.0]);
        assert_eq!(seconds(&uncaptioned, "start_time"), [21.0]);
        assert_eq!(texts(&captioned, "captions"), [vec!["a start"], vec!["a middle"]]);
        assert_eq!(texts(&uncaptioned, "grounding"), [vec!["a camera", "a car"]]);
        assert!((seconds(&uncaptioned, "end_time")[0] - 25.0).abs() < 1e-6);

        let film_digest = sz::SHA256::hash(&fs::read(&path).unwrap());
        for (batch, row, start) in [(&captioned, 1, &b"12000"[..]), (&uncaptioned, 0, &b"21000"[..])] {
            let clip = batch["mp4"].as_binary::<i32>().value(row);
            assert_eq!(bytes(batch, "key", row), sz::SHA256::hash(clip));
            assert_eq!(bytes(batch, "item", row), uuid("clip", &[&film_digest, &[0], start]));
            assert_eq!(bytes(batch, "source", row), uuid("file", &[&film_digest]));
        }
        let journal = fs::read_to_string(root.path().join("journal.tsv")).unwrap();
        assert_eq!(from_hex(&journal[..64]), Some(film_digest));
        assert!(journal.ends_with("\tlong\t3 clips\n"));

        let set = FilmSet::find("mevid").unwrap();
        let mut reread = Inventory { set, films: Films::default(), ..inventory };
        reread.read_shards(&home, &mut footprint).unwrap();
        assert_eq!(reread.numbers, [1, 1, 0, 0]);
        assert!(reread.held.contains(b"long"));
    }

    #[test]
    fn a_short_film_stays_whole_and_others_than_8_bit_420_become_it_in_their_range() {
        let root = tempfile::tempdir().unwrap();
        let pass = pass(root.path());
        let films = [(101, 5, "yuv420p", r#""a short film""#), (102, 4, "yuv420p10le", r#""a deep film""#)];
        pe_video(&pass.sources, "000000", "64x48", &[films[0], films[1], (103, 4, "yuvj444p", r#""a full film""#)]);
        write(&pass, &Home::of(&pass, &FilmSet::find(&pass.set).unwrap()).unwrap());

        let batch = read(&pass.output.join("pe-video/v4/train/human-00000.parquet"));
        let row = |video_id: &str| video_ids(&batch).iter().position(|held| *held == video_id).unwrap();
        assert_eq!(texts(&batch, "captions")[row("101")], ["a short film"]);
        assert_eq!(texts(&batch, "grounding")[row("101")], ["test", "101"]);
        assert_eq!(seconds(&batch, "start_time"), [0.0; 3]);
        assert!((seconds(&batch, "end_time")[row("101")] - 5.0).abs() < 0.2);

        for (video_id, pixels) in [("102", "yuv420p"), ("103", "yuvj420p")] {
            let clip = root.path().join("clip.mp4");
            fs::write(&clip, batch["mp4"].as_binary::<i32>().value(row(video_id))).unwrap();
            let found = probe(clip.to_str().unwrap()).unwrap();
            assert_eq!((found.codec.as_str(), found.pixels.as_str()), ("h264", pixels));
        }
    }

    #[test]
    fn films_without_a_caption_or_of_bytes_packed_before_stay_out_and_withheld_ones_go_to_test() {
        let root = tempfile::tempdir().unwrap();
        let mut pass = pass(root.path());
        let caption = r#""a film""#;
        let films = [(101, 3, "yuv420p", caption), (102, 4, "yuv420p", "NaN"), (103, 4, "yuv420p", caption)];
        pe_video(&pass.sources, "000000", "64x48", &[films[0], films[1], films[2], (104, 3, "yuv420p", caption)]);
        let withhold = root.path().join("withhold.txt");
        fs::write(&withhold, "103\n").unwrap();
        pass.withhold = Some(withhold);
        write(&pass, &Home::of(&pass, &FilmSet::find(&pass.set).unwrap()).unwrap());

        let folder = pass.output.join("pe-video/v4");
        let train = read(&folder.join("train/human-00000.parquet"));
        let [packed] = video_ids(&train)[..] else { panic!("one film of the two of the same bytes is packed") };
        let duplicate = if packed == "101" { "104" } else { "101" };
        assert_eq!(video_ids(&read(&folder.join("test/excluded-overlap-human-00000.parquet"))), ["103"]);
        let journal = fs::read_to_string(pass.state.join("pe-video-human.tsv")).unwrap();
        assert!(journal.contains("\t102\tleft out: no human caption\n"));
        assert!(journal.contains(&format!("\t{duplicate}\tduplicate of a film of this pass\n")));
    }

    #[test]
    fn a_rerun_takes_no_film_twice_and_put_shards_leave_the_output() {
        let root = tempfile::tempdir().unwrap();
        let pass = pass(root.path());
        pe_video(
            &pass.sources,
            "000000",
            "64x48",
            &[(101, 5, "yuv420p", r#""a film""#), (102, 4, "yuv420p10le", r#""a film""#)],
        );
        let bucket = root.path().join("bucket/pe-video/v4");
        let home = || folder_store(&bucket);
        write(&pass, &home());
        let count = |folder: &Path| fs::read_dir(folder).map_or(0, |entries| entries.count());
        assert_eq!(count(&bucket.join("train")), 1);
        assert_eq!(count(&pass.output.join("pe-video/v4/train")), 0);

        write(&pass, &home());
        assert_eq!(count(&bucket.join("train")), 1);
        // Without the journal, the films' `video_id` in the store still holds them back.
        fs::remove_dir_all(&pass.state).unwrap();
        write(&pass, &home());
        assert_eq!(count(&bucket.join("train")), 1);
        assert_eq!(fs::read_to_string(pass.state.join("pe-video-human.tsv")).unwrap(), "");
    }

    #[test]
    fn two_sets_of_one_folder_hold_back_none_of_each_others_films() {
        let root = tempfile::tempdir().unwrap();
        let mut pass = pass(root.path());
        pe_video(&pass.sources, "000000", "64x48", &[(101, 5, "yuv420p", r#""a film""#)]);
        fs::create_dir(pass.sources.join("extended")).unwrap();
        fs::copy(pass.sources.join("train/000000.tar"), pass.sources.join("extended/000000.tar")).unwrap();
        for set in ["pe-video-human", "pe-video", "pe-video-human", "pe-video"] {
            pass.set = set.into();
            write(&pass, &Home::of(&pass, &FilmSet::find(set).unwrap()).unwrap());
            assert!(pass.state.join(format!("{set}.tsv")).exists());
            // A set's own shards still hold its films back without its journal.
            fs::remove_dir_all(&pass.state).unwrap();
        }
        let shards = fs::read_dir(pass.output.join("pe-video/v4/train")).unwrap();
        let mut shards: Vec<_> = shards.map(|shard| shard.unwrap().file_name()).collect();
        shards.sort_unstable();
        assert_eq!(shards, ["human-00000.parquet", "uncaptioned-00000.parquet"]);
    }

    #[test]
    fn pairs_are_drawn_to_a_cap_unless_all_are_asked_for() {
        let parse = |flags: &[&str]| {
            let start = ["pack", "pairs", "c4-200m", "--sources", "downloads", "--output", "corpus"];
            Arguments::try_parse_from(start.iter().chain(flags)).map(|arguments| match arguments.verb {
                Verb::Pairs(pairs) => (pairs.limit.get(), pairs.parts),
                _ => unreachable!(),
            })
        };
        assert_eq!(parse(&[]).unwrap(), (2_000_000, None));
        assert_eq!(parse(&["--parts", "4"]).unwrap().1, Some(4));
        assert!(parse(&["--limit", "0"]).is_err());
        assert!(parse(&["--limit", "5", "--parts", "4"]).is_err());
    }

    #[test]
    fn a_film_whose_captioned_shard_alone_was_complete_is_cut_again_for_the_rest() {
        let root = tempfile::tempdir().unwrap();
        let (inventory, home, _) = long_film(root.path(), Journal::default());
        pack_all(&inventory, &home, &root.path().join("scratch"));
        let digest = fs::read_to_string(&inventory.journal_path).unwrap()[..64].to_string();
        // As a stopped run leaves it: the captioned shard complete, the uncaptioned one lost.
        fs::remove_file(inventory.local.join("train/uncaptioned-00000.parquet")).unwrap();
        fs::write(&inventory.journal_path, format!("{digest}\tlong\tpart 1\n")).unwrap();

        let (inventory, home, _) = long_film(root.path(), Journal::read(&inventory.journal_path).unwrap());
        assert!(inventory.held.contains(b"long"));
        pack_all(&inventory, &home, &root.path().join("scratch"));
        assert_eq!(names(&inventory.local.join("train")), ["captioned-00000.parquet", "uncaptioned-00000.parquet"]);
        assert_eq!(seconds(&read(&inventory.local.join("train/uncaptioned-00000.parquet")), "start_time"), [21.0]);
        assert!(fs::read_to_string(&inventory.journal_path).unwrap().ends_with("\tlong\t1 clips\n"));
    }

    #[test]
    fn withheld_films_roll_like_train_into_one_shard_a_worker() {
        let root = tempfile::tempdir().unwrap();
        let mut pass = pass(root.path());
        pass.threads = NonZeroUsize::new(2);
        let caption = r#""a film""#;
        let train: Vec<_> = (0..6).map(|at| (200 + at, 10 + at, "yuv420p", caption)).collect();
        pe_video(&pass.sources, "000000", "320x240", &train);
        let withheld: Vec<_> = (0..5).map(|at| (300 + at, 1 + at, "yuv420p", caption)).collect();
        pe_video(&pass.sources, "000001", "64x48", &withheld);
        let withhold = root.path().join("withhold.txt");
        fs::write(&withhold, "300\n301\n302\n303\n304\n").unwrap();
        pass.withhold = Some(withhold);
        // A shard holds about one train film, while all five withheld films fit in one.
        let film_bytes = |seconds: u32, size: &str| {
            fs::metadata(pass.sources.join(format!("{seconds}-{size}-yuv420p.mp4"))).unwrap().len()
        };
        let shard_bytes = (10..16).map(|seconds| film_bytes(seconds, "320x240")).min().unwrap() * 9 / 10;
        assert!((1..6).map(|seconds| film_bytes(seconds, "64x48")).sum::<u64>() * 11 / 10 < shard_bytes);
        let bucket = root.path().join("bucket/pe-video/v4");
        write_shards_of(&pass, &folder_store(&bucket), shard_bytes as usize);

        assert!(names(&bucket.join("train")).len() >= 3);
        let tests = names(&bucket.join("test"));
        assert!((1..=2).contains(&tests.len()), "{tests:?}");
        let rows: usize = tests.iter().map(|name| read(&bucket.join("test").join(name)).num_rows()).sum();
        assert_eq!(rows, 5);
    }

    #[test]
    fn merge_rewrites_small_shards_into_one_in_their_order() {
        let root = tempfile::tempdir().unwrap();
        let pass = pass(root.path());
        let films: Vec<_> = (0..4).map(|at| (101 + at, 1 + at, "yuv420p", r#""a film""#)).collect();
        pe_video(&pass.sources, "000000", "64x48", &films);
        let bucket = root.path().join("bucket/pe-video/v4");
        // A shard of one byte is full after each film.
        write_shards_of(&pass, &folder_store(&bucket), 1);
        let before = names(&bucket.join("train"));
        assert_eq!(
            before,
            ["human-00000.parquet", "human-00001.parquet", "human-00002.parquet", "human-00003.parquet"]
        );
        // The second shard is from before the clips' extents were stored.
        let older = bucket.join("train").join(&before[1]);
        let mut batch = read(&older);
        for name in ["stored_width", "stored_height", "stored_frames", "stored_seconds", "film_has_sound"] {
            batch.remove_column(batch.schema().index_of(name).unwrap());
        }
        let mut writer =
            parquet_and_tar_shards::writer(File::create(&older).unwrap(), batch.schema(), usize::MAX).unwrap();
        writer.write(&batch).unwrap();
        writer.close().unwrap();
        let mut batches: Vec<_> = before.iter().map(|name| read(&bucket.join("train").join(name))).collect();
        let whole = batches[0].schema();
        let column = |field: &Arc<Field>| {
            batch.column_by_name(field.name()).cloned().unwrap_or_else(|| new_null_array(field.data_type(), 1))
        };
        batches[1] = RecordBatch::try_new(whole.clone(), whole.fields().iter().map(column).collect()).unwrap();
        let rows = arrow::compute::concat_batches(&batches[0].schema(), &batches).unwrap();

        let store = folder_store(&bucket).store;
        let kept = root.path().join("kept");
        fs::create_dir_all(&kept).unwrap();
        before.iter().for_each(|name| _ = fs::copy(bucket.join("train").join(name), kept.join(name)).unwrap());
        let merging = root.path().join("merging");
        assert_eq!(merge(&store, "train/human", &merging, 1 << 30, &mut Footprint::start()).unwrap(), 4);
        assert_eq!(names(&bucket.join("train")), ["human-00004.parquet"]);
        assert_eq!(read(&bucket.join("train/human-00004.parquet")), rows);

        // As a merge that stopped after its put leaves it: the sources, and its files in scratch.
        let merged = merging.join("human-00004.parquet");
        before.iter().for_each(|name| _ = fs::copy(kept.join(name), bucket.join("train").join(name)).unwrap());
        fs::copy(bucket.join("train/human-00004.parquet"), &merged).unwrap();
        let listed = before.iter().map(|name| format!("train/{name}\t\n")).collect::<String>();
        fs::write(sources_of(&merged), format!("train/human-00004.parquet\n{listed}")).unwrap();
        assert_eq!(merge(&store, "train/human", &merging, 1 << 30, &mut Footprint::start()).unwrap(), 0);
        assert_eq!(names(&bucket.join("train")), ["human-00004.parquet"]);
        assert_eq!(names(&merging), Vec::<String>::new());
    }

    #[test]
    fn only_8_bit_420_in_a_demuxable_codec_is_remuxed_and_starts_are_decimal() {
        let probe = |codec: &str, pixels: &str| Probe {
            codec: codec.into(),
            pixels: pixels.into(),
            range: "tv".into(),
            seconds: 0.0,
        };
        let remuxed = [("h264", "yuv420p"), ("h264", "yuvj420p"), ("hevc", "yuv420p")];
        assert!(remuxed.iter().all(|&(codec, pixels)| !probe(codec, pixels).needs_transcoding()));
        let transcoded = [("h264", "yuv444p"), ("h264", "yuv420p10le"), ("h264", "yuv422p"), ("mjpeg", "yuvj420p")];
        assert!(transcoded.iter().all(|&(codec, pixels)| probe(codec, pixels).needs_transcoding()));
        assert_eq!(probe("h264", "yuvj444p").kept_range(), "pc");
        assert_eq!(probe("h264", "yuv444p").kept_range(), "tv");
        let mut digits = [0; 20];
        assert_eq!(decimal(0, &mut digits), b"0");
        assert_eq!(decimal(10440, &mut digits), b"10440");
    }
}
