//! Names every member of a shard by the SHA-256 of its stored bytes, and changes nothing else.
//!
//! It rekeys each shard in one pass: it hashes the members of its `.tar`, or the files in its rows,
//! 16 at a time, renames only their 512-byte headers, proves the new archive with another parser,
//! and writes the Parquet file again with `key` as 32 bytes and every other column chunk copied
//! byte for byte. Before a dataset's first shard is replaced, its old keys are checked against `v1`
//! and every listed row of it is found by them; once its shards are replaced, each list is written
//! again with the shard, row and new key of its rows, its new fingerprint where it carries one, and
//! the new key of its test picture, every other column and the order of all as they were.
//!
//! File: scripts/tools/rekey_bucket_shards_by_sha256.rs
//! Author: Ash Vardanian
//! Date: December 28, 2026

use std::collections::{HashMap, HashSet};
use std::fmt::Write as _;
use std::fs::{self, File};
use std::io::Cursor;
use std::num::{NonZeroU64, NonZeroUsize};
use std::ops::{AddAssign, Range};
use std::path::{Component, Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant, SystemTime};

use anyhow::{Context, Result, bail, ensure};
use arrow::array::{
    Array, ArrayRef, AsArray, BooleanArray, FixedSizeBinaryArray, FixedSizeBinaryBuilder, RecordBatch, StringArray,
    StringBuilder, UInt64Array, UInt64Builder,
};
use arrow::buffer::Buffer;
use arrow::compute::{cast, concat_batches, filter_record_batch, take};
use arrow::datatypes::{DataType, Field, Float64Type, Int64Type, Schema, SchemaRef};
use aws_sdk_s3::primitives::{DateTime, DateTimeFormat};
use bytes::Bytes;
use clap::Parser;
use corpus_tools::library::bucket_or_folder_store::{
    FOOTER, JOURNAL, Journal, Object, Pieces, Store, StoreOptions, Stored, append_lines, checksum_of, map, open_lines,
    read_finished, read_footer, replaces_in_place, write_whole,
};
use corpus_tools::library::parquet_and_tar_shards::{self, LISTED_COLUMNS, TAR_BLOCK};
use corpus_tools::library::row_keys_and_fingerprints::{
    self, FILMS, KeyForm, Keys, NAME_COLUMNS, PICTURES, fingerprint_rows_of, printed_columns, read_hex,
};
use corpus_tools::library::worker_pools_and_footprint::{self, Footprint};
use forkunion as fu;
use parquet::arrow::arrow_reader::{ArrowReaderMetadata, ParquetRecordBatchReader, ParquetRecordBatchReaderBuilder};
use parquet::arrow::arrow_writer::{ArrowWriterOptions, compute_leaves};
use parquet::arrow::{ARROW_SCHEMA_META_KEY, ArrowSchemaConverter, ArrowWriter, ProjectionMask};
use parquet::basic::{Compression, ZstdLevel};
use parquet::column::writer::ColumnCloseResult;
use parquet::file::metadata::KeyValue;
use parquet::file::properties::{EnabledStatistics, WriterProperties};
use parquet::file::reader::ChunkReader;
use parquet::schema::types::{SchemaDescriptor, Type};
use stringzilla as sz;

/// Of the shards of a dataset, the first and every fiftieth after it are read back whole.
const READ_BACK_EVERY: usize = 50;
/// Rows withheld from a training shard, which still point into its archive.
const WITHHELD_PREFIX: &str = "excluded-overlap-";
/// Frozen tests are compared by checksum, so they keep their bytes.
const FROZEN: &str = "frozen";
const OFFSET: &str = "tar_byte_offset";
/// Where a clip starts in its film, in seconds.
const START: &str = "start_time";
const LENGTH: &str = "tar_byte_length";
/// The column of a recording, a struct that holds its bytes.
const RECORDING: &str = "audio";
/// What a list holds in `row_sha256` for a row it did not fingerprint.
const UNPRINTED: &str = "0";
/// How the files begin that name the listed rows of the shards replaced, one from each worker,
/// until every list is written.
const RENAMED_PREFIX: &str = "renamed";
/// The lines of the journal of `rekey`.
const REKEYED: Journal = Journal { verb: "rekey", fields: 8..=8, etag: 5 };
/// The field of those lines that holds the checksum.
const REKEYED_CHECKSUM: usize = 6;
/// The release that the rekey leaves as it was, whose rows stand where they stand in `v4`.
const OLD_RELEASE: &str = "v1";
const NEW_RELEASE: &str = "v4";
const LISTS: &str = "lists";
const KEY: &str = "key";
/// The longest extension a member keeps.
const EXTENSION: usize = 8;
/// A worker holds the old and new bytes of its shard, or the new ones and those read back.
const COPIES_HELD: u64 = 2;

/// Names every member of a shard by the SHA-256 of its stored bytes, and changes nothing else:
/// rekeys the shards under each prefix in turn, with the lists that name their rows.
#[derive(Parser)]
struct Arguments {
    /// Datasets, releases or shards, as `coco-captions/v4`, rekeyed one after another. With
    /// `--lists`, each is a whole `v4` release, since a listed row may be in any of its splits.
    #[arg(required = true)]
    prefixes: Vec<String>,
    #[command(flatten)]
    store: StoreOptions,
    /// Keeps the journal, whose finished shards a rerun skips, the lists written again under
    /// `lists`, and until every list is written, the names of their rows in the shards replaced.
    #[arg(long)]
    state: PathBuf,
    /// Lists that name rows by `shard` and `row`, by `shard` and `key`, or by the old `key` alone,
    /// with `row_sha256` or without: tab-separated with a header, or Parquet. One given as
    /// `s3://<bucket>/<key>` is read from the store and replaced there; its own dataset is the one
    /// whose rows it names by old key alone.
    #[arg(long, num_args = 1..)]
    lists: Vec<PathBuf>,
    /// Bytes a second in each direction, as `300M`, which the workers share equally.
    #[arg(long, value_parser = |text: &str| read_size(text, 1000))]
    rate: Option<NonZeroU64>,
    /// Shards handled at once, by default one for each core that the process may use. Each worker
    /// holds one whole shard twice. They share 32 requests to a bucket, and above 32 have one each.
    #[arg(long)]
    threads: Option<NonZeroUsize>,
    /// Bytes that the shards handled at once may take, as `200G` in units of 1024. A dataset gets
    /// as many workers as twice its largest shard, archive and Parquet files, fits; one whose
    /// largest does not fit twice is refused before any of it is read. Old keys and lists come on
    /// top.
    #[arg(long, value_parser = |text: &str| read_size(text, 1024))]
    memory: Option<NonZeroU64>,
}

fn main() -> Result<()> {
    let arguments = Arguments::parse();
    let mut footprint = Footprint::start();
    let done = rekey_shards(arguments, &mut footprint);
    footprint.print()?;
    done
}

/// Reads a number of bytes, as `300M`, in powers of `unit`.
fn read_size(text: &str, unit: u64) -> Result<NonZeroU64> {
    let (digits, scale) = match text.as_bytes().last() {
        Some(b'K') => (&text[..text.len() - 1], unit),
        Some(b'M') => (&text[..text.len() - 1], unit.pow(2)),
        Some(b'G') => (&text[..text.len() - 1], unit.pow(3)),
        _ => (text, 1),
    };
    let size = digits.parse::<u64>()?.checked_mul(scale).context("it is too many bytes")?;
    NonZeroU64::new(size).context("it is zero")
}

/// Paces one thread's transfers in one direction to a number of bytes a second.
struct Rate {
    bytes_per_second: NonZeroU64,
    next: Instant,
}

impl Rate {
    fn new(bytes_per_second: NonZeroU64) -> Self {
        Self { bytes_per_second, next: Instant::now() }
    }

    /// Waits for the turn of a transfer of so many bytes.
    fn wait(&mut self, bytes: u64) {
        let duration = Duration::from_secs_f64(bytes as f64 / self.bytes_per_second.get() as f64);
        let start = self.next.max(Instant::now());
        self.next = start + duration;
        std::thread::sleep(start.saturating_duration_since(Instant::now()));
    }
}

/// How much of a replaced object is read back from the store and compared.
#[derive(Clone, Copy)]
enum ReadBack {
    End,
    Whole,
}

/// One thread's way to the store: its share of the pace each way, and what it moved.
struct Transfers {
    store: Store,
    reads: Option<Rate>,
    writes: Option<Rate>,
    footprint: Footprint,
}

impl Transfers {
    fn new(store: &Store) -> Self {
        Self { store: store.clone(), reads: None, writes: None, footprint: Footprint::start() }
    }

    /// Makes this thread one of `threads`, which take equal shares of `rate` and of the requests.
    fn pace(&mut self, rate: Option<NonZeroU64>, threads: NonZeroUsize) {
        let share = rate.map(|rate| NonZeroU64::new(rate.get() / threads.get() as u64).unwrap_or(NonZeroU64::MIN));
        (self.reads, self.writes) = (share.map(Rate::new), share.map(Rate::new));
        self.store = self.store.shared_by(threads.get());
    }

    fn read(&mut self, object: &Object, range: Range<u64>, total: &mut RekeyTotal) -> Result<Bytes> {
        ensure!(range.start < range.end, "{} is empty", object.key);
        let pieces = self.read_ranges(object, std::slice::from_ref(&range), total)?;
        Ok(pieces.get_bytes(range.start, usize::try_from(range.end - range.start)?)?)
    }

    fn read_ranges(&mut self, object: &Object, ranges: &[Range<u64>], total: &mut RekeyTotal) -> Result<Pieces> {
        let length = ranges.iter().map(|range| range.end - range.start).sum();
        if let Some(rate) = &mut self.reads {
            rate.wait(length);
        }
        total.read += length;
        self.store.read(object, ranges, &mut self.footprint)
    }

    fn read_footer(&mut self, object: &Object, total: &mut RekeyTotal) -> Result<ArrowReaderMetadata> {
        let read = |range: Range<u64>| {
            let start = range.start;
            Ok(Pieces { size: object.size, parts: vec![(start, self.read(object, range, total)?)] })
        };
        Ok(read_footer(object, FOOTER, read)?.1)
    }

    /// Stores the bytes over the object, if it is given and still the one that was read, or else
    /// only where nothing is, and reads them back.
    fn put(
        &mut self,
        key: &str,
        bytes: Bytes,
        replaced: Option<&Object>,
        read_back: ReadBack,
        total: &mut RekeyTotal,
    ) -> Result<Stored> {
        if let Some(rate) = &mut self.writes {
            rate.wait(bytes.len() as u64);
        }
        let stored = self.store.put(key, bytes.clone(), replaced, &mut self.footprint)?;
        total.sent += stored.sent;
        let end = match read_back {
            ReadBack::Whole => bytes,
            ReadBack::End => bytes.slice(bytes.len().saturating_sub(usize::try_from(FOOTER)?)..),
        };
        if let Some(rate) = &mut self.reads {
            rate.wait(end.len() as u64);
        }
        self.store.verify(key, &stored, &end, &mut self.footprint)?;
        total.read += end.len() as u64;
        Ok(stored)
    }
}

/// What one pass over a shard reads and replaces: the archive its rows lie in, if they lie in one,
/// and the Parquet files whose rows name its members, its own first.
struct Shard {
    tar: Option<Object>,
    parquets: Vec<Object>,
    read_back: ReadBack,
}

impl Shard {
    fn objects(&self) -> impl Iterator<Item = &Object> {
        self.parquets.iter().chain(&self.tar)
    }
}

/// The objects of one dataset under a prefix: its shards, and those that are no shard's.
struct Dataset {
    name: String,
    shards: Vec<Shard>,
    others: Vec<Object>,
}

impl Dataset {
    /// Prints why nothing of the dataset is replaced, and counts each of its objects as refused.
    fn refuse(&self, reasons: &[anyhow::Error], done: &mut RekeyTotal, seconds: f64) -> Result<()> {
        reasons.iter().for_each(|reason| println!("{}\tstopped\t{reason:#}", self.name));
        for object in self.shards.iter().flat_map(Shard::objects).chain(&self.others) {
            println!("{}\trefused\tits dataset is stopped", object.key);
            done.refused += 1;
        }
        print_dataset(&self.name, done.objects(), done, seconds)
    }
}

/// Why an object keeps its bytes.
#[derive(Clone, Copy)]
enum Skip {
    Frozen,
    NoShard,
    NoKey,
    RekeyedBefore,
    NoFile,
    OddKey,
    KeptWithShard,
}

/// Every reason, in the order the listing counts them.
const SKIPS: [Skip; 7] =
    [Skip::Frozen, Skip::NoShard, Skip::NoKey, Skip::RekeyedBefore, Skip::NoFile, Skip::OddKey, Skip::KeptWithShard];

impl Skip {
    fn reason(self) -> &'static str {
        match self {
            Skip::Frozen => "by name",
            Skip::NoShard => "not a shard",
            Skip::NoKey => "no key",
            Skip::RekeyedBefore => "rekeyed before",
            Skip::NoFile => "no archive or file to hash",
            Skip::OddKey => "a key that is not 16 hexadecimal digits",
            Skip::KeptWithShard => "its shard keeps its keys",
        }
    }

    /// Skipped by name, as a frozen test is, or else for the reason given.
    fn of(key: &str, otherwise: Skip) -> Skip {
        if file_name(key).starts_with(FROZEN) { Skip::Frozen } else { otherwise }
    }
}

/// Where the files that a Parquet file's rows name are.
enum Form {
    Archive,
    /// In the rows, in this column.
    Inline(usize),
}

/// Whether a Parquet file's rows have `item` and `source`, or are a dataset's own withheld rows,
/// which have none on purpose, since nothing trains or scores on them.
#[derive(Clone, Copy)]
enum Naming {
    Named,
    Withheld,
}

/// A Parquet file to rekey, read whole.
struct Table {
    object: Object,
    footer: ArrowReaderMetadata,
    bytes: Bytes,
    form: Form,
    naming: Naming,
    /// Of each row, its 16 hexadecimal digits.
    old_keys: Vec<[u8; 16]>,
}

/// What reading a Parquet file found: a table to rekey, a reason to keep it, or an odd key.
enum TableFound {
    Rekey(Table),
    Keep(Skip),
    /// A key that is not 16 hexadecimal digits, as it reads.
    Odd(String),
}

/// What one worker reuses from shard to shard.
#[derive(Default)]
struct RekeyScratch {
    members: Vec<Member>,
    /// Of each member, in the archive's order.
    keys: Vec<[u8; 32]>,
    hashed: Vec<[u8; 32]>,
    /// Of each row of one Parquet file.
    row_keys: Vec<[u8; 32]>,
    /// Whether a row names each member.
    named: Vec<bool>,
    listed: Vec<usize>,
}

/// What became of the objects of some shards, each counted once, and what moving them cost.
#[derive(Clone, Copy, Default)]
struct RekeyTotal {
    rekeyed: usize,
    rows: usize,
    archives: usize,
    members: usize,
    unnamed: usize,
    finished: usize,
    refused: usize,
    /// By the place of the reason in `SKIPS`.
    skipped: [usize; SKIPS.len()],
    /// Shards rekeyed with no `v1` to check their old keys against.
    without_v1: usize,
    read: u64,
    sent: u64,
}

impl RekeyTotal {
    fn objects(&self) -> usize {
        self.rekeyed + self.archives + self.finished + self.refused + self.skipped.iter().sum::<usize>()
    }

    fn skip(&mut self, skip: Skip) {
        self.skipped[skip as usize] += 1;
    }
}

impl AddAssign for RekeyTotal {
    fn add_assign(&mut self, more: Self) {
        self.rekeyed += more.rekeyed;
        self.rows += more.rows;
        self.archives += more.archives;
        self.members += more.members;
        self.unnamed += more.unnamed;
        self.finished += more.finished;
        self.refused += more.refused;
        self.skipped.iter_mut().zip(more.skipped).for_each(|(skipped, more)| *skipped += more);
        self.without_v1 += more.without_v1;
        self.read += more.read;
        self.sent += more.sent;
    }
}

/// What one thread owns while it rekeys: its transfers, its scratch, its own handles on the state's
/// files, and what it found, which the caller drains after each pool.
struct RekeyWorker {
    transfers: Transfers,
    scratch: RekeyScratch,
    total: RekeyTotal,
    /// The Parquet files whose keys are new now.
    rekeyed: Vec<String>,
    /// The new names of the listed rows of the shards it replaced, by the numbers of their files.
    renamed: Vec<(u32, u32, NewNames)>,
    /// The old keys of the Parquet files it read, by their numbers.
    old_keys: Vec<(u32, Result<OldKeysOf>)>,
    /// The numbers of the Parquet files it found keep their keys.
    kept: Vec<u32>,
    /// Opened to append by every worker, so the system keeps each line that one writes whole.
    journal: File,
    /// This worker's own, where lists are given, since it writes many lines at once.
    renamed_rows: Option<File>,
}

impl RekeyWorker {
    fn new(store: &Store, pass: &RekeyPass, at: usize) -> Result<Self> {
        Ok(Self {
            transfers: Transfers::new(store),
            scratch: RekeyScratch::default(),
            total: RekeyTotal::default(),
            rekeyed: Vec::new(),
            renamed: Vec::new(),
            old_keys: Vec::new(),
            kept: Vec::new(),
            journal: open_lines(&pass.state.join(JOURNAL))?,
            renamed_rows: match pass.has_lists {
                true => Some(open_lines(&pass.state.join(format!("{RENAMED_PREFIX}-{at}.tsv")))?),
                false => None,
            },
        })
    }
}

struct RekeyPass {
    state: PathBuf,
    /// The ETag, or in a folder the checksum, that each finished object had, by its key.
    finished: HashMap<String, String>,
    /// Whether the names of listed rows are recorded before their shards are replaced.
    has_lists: bool,
}

fn file_name(key: &str) -> &str {
    key.rsplit('/').next().unwrap_or(key)
}

/// Whether the object lies where shards do, at `<dataset>/<release>/<split>/<file>`.
fn is_shard(key: &str) -> bool {
    let mut parts = key.split('/');
    let split = parts.nth(2);
    key.ends_with(".parquet") && parts.count() == 1 && split.is_some_and(|split| split != "annotations")
}

/// The training shard whose archive the withheld rows of a record point into.
fn training_shard_of(record: &str) -> Option<String> {
    let (release, file) = record.rsplit_once("/test/")?;
    Some(format!("{release}/train/{}", file.strip_prefix(WITHHELD_PREFIX)?))
}

/// Appends each old key, or returns the first that is not 16 lowercase hexadecimal digits.
fn read_old_keys(column: &ArrayRef, old_keys: &mut Vec<[u8; 16]>) -> Result<Option<String>> {
    let mut read = |key: Option<&str>| {
        let digits = key.and_then(|key| <[u8; 16]>::try_from(key.as_bytes()).ok());
        match digits.filter(|digits| digits.iter().all(|digit| matches!(digit, b'0'..=b'9' | b'a'..=b'f'))) {
            Some(digits) => {
                old_keys.push(digits);
                None
            }
            None => Some(key.map_or("none".into(), |key| format!("{:?}", key.chars().take(60).collect::<String>()))),
        }
    };
    Ok(match column.data_type() {
        DataType::Utf8 => column.as_string::<i32>().iter().find_map(&mut read),
        DataType::LargeUtf8 => column.as_string::<i64>().iter().find_map(&mut read),
        DataType::Utf8View => column.as_string_view().iter().find_map(&mut read),
        kind => bail!("its key is {kind}"),
    })
}

/// Appends the key of each row's member, which its offset and length name.
fn keys_by_members(table: &Table, scratch: &mut RekeyScratch) -> Result<()> {
    let RekeyScratch { members, keys, row_keys, named, .. } = scratch;
    let mask = ProjectionMask::columns(table.footer.parquet_schema(), [OFFSET, LENGTH]);
    let reader = ParquetRecordBatchReaderBuilder::new_with_metadata(table.bytes.clone(), table.footer.clone());
    for batch in reader.with_projection(mask).build()? {
        let batch = batch?;
        let [offsets, lengths] = [OFFSET, LENGTH].map(|name| cast(&batch[name], &DataType::Int64));
        let (offsets, lengths) = (offsets?, lengths?);
        let (offsets, lengths) = (offsets.as_primitive::<Int64Type>(), lengths.as_primitive::<Int64Type>());
        ensure!(offsets.null_count() + lengths.null_count() == 0, "a row has no place in the archive");
        for (&offset, &length) in offsets.values().iter().zip(lengths.values()) {
            let at = usize::try_from(offset).ok().and_then(|at| members.binary_search_by_key(&at, Member::offset).ok());
            let at = at.with_context(|| format!("no member starts at {offset}"))?;
            let member = members[at];
            ensure!(
                usize::try_from(length) == Ok(member.length),
                "the member at {offset} is {} bytes, not {length}",
                member.length
            );
            named[at] = true;
            row_keys.push(keys[at]);
        }
    }
    Ok(())
}

/// Appends the SHA-256 of each row's file.
fn hash_files(column: &ArrayRef, row_keys: &mut Vec<[u8; 32]>) -> Result<()> {
    ensure!(column.null_count() == 0, "a row holds no file");
    match column.data_type() {
        DataType::Binary => row_keys_and_fingerprints::sha256_many(
            &column.as_binary::<i32>().iter().flatten().collect::<Vec<_>>(),
            row_keys,
        ),
        DataType::LargeBinary => row_keys_and_fingerprints::sha256_many(
            &column.as_binary::<i64>().iter().flatten().collect::<Vec<_>>(),
            row_keys,
        ),
        DataType::BinaryView => row_keys_and_fingerprints::sha256_many(
            &column.as_binary_view().iter().flatten().collect::<Vec<_>>(),
            row_keys,
        ),
        DataType::Struct(_) => {
            let bytes = column.as_struct().column_by_name("bytes").context("its files have no bytes")?;
            hash_files(bytes, row_keys)
        }
        kind => bail!("its files are {kind}"),
    }
}

impl RekeyPass {
    /// The pass over a state folder, whose files lose a last line that a stopped run left
    /// unfinished, and the caller's own handle on its journal.
    fn open(state: &Path, lists: &[PathBuf], store: &Store) -> Result<(Self, File)> {
        fs::create_dir_all(state)?;
        let journal = open_lines(&state.join(JOURNAL))?;
        let etag = if let Store::Folder { .. } = store { REKEYED_CHECKSUM } else { REKEYED.etag };
        let finished = read_finished(&state.join(JOURNAL), &Journal { etag, ..REKEYED })?;
        Ok((Self { state: state.into(), finished, has_lists: !lists.is_empty() }, journal))
    }

    /// The files of an earlier run that name listed rows.
    fn renamed_files(&self) -> Result<Vec<PathBuf>> {
        let paths = fs::read_dir(&self.state)?.map(|entry| Ok(entry?.path()));
        let is_one = |path: &PathBuf| {
            let name = path.file_name().and_then(|name| name.to_str());
            name.is_some_and(|name| name.starts_with(RENAMED_PREFIX) && name.ends_with(".tsv"))
        };
        paths.filter(|path| path.as_ref().map_or(true, is_one)).collect()
    }

    /// The objects under the prefix by dataset: each Parquet file with its archive and the records
    /// of rows withheld from it, and every other object.
    fn list_datasets(&self, store: &Store, prefix: &str) -> Result<Vec<Dataset>> {
        let mut objects = store.list(prefix)?;
        objects.iter_mut().try_for_each(|object| self.identify(object, store))?;
        let find = |key: &str| objects.binary_search_by(|object| object.key.as_str().cmp(key)).ok();
        let (mut shards, mut places, mut claimed) = (Vec::new(), HashMap::new(), HashSet::new());
        let parquets = objects.iter().filter(|object| is_shard(&object.key));
        for object in parquets.clone().filter(|object| !file_name(&object.key).starts_with(WITHHELD_PREFIX)) {
            let tar = find(&format!("{}.tar", object.key.trim_end_matches(".parquet"))).map(|at| &objects[at]);
            places.insert(object.key.as_str(), shards.len());
            claimed.extend(tar.iter().map(|tar| tar.key.as_str()).chain([object.key.as_str()]));
            shards.push(Shard { tar: tar.cloned(), parquets: vec![object.clone()], read_back: ReadBack::End });
        }
        for record in parquets.filter(|object| file_name(&object.key).starts_with(WITHHELD_PREFIX)) {
            claimed.insert(record.key.as_str());
            match training_shard_of(&record.key).and_then(|key| places.get(key.as_str()).copied()) {
                Some(at) => shards[at].parquets.push(record.clone()),
                None => shards.push(Shard { tar: None, parquets: vec![record.clone()], read_back: ReadBack::End }),
            }
        }
        shards.sort_by(|one, other| one.parquets[0].key.cmp(&other.parquets[0].key));
        let mut datasets = Vec::<Dataset>::new();
        for shard in shards {
            let name = dataset_of(&shard.parquets[0].key);
            let release = |shard: &Shard| shard.parquets[0].key.split('/').nth(1).map(String::from);
            match datasets.last_mut().filter(|dataset| dataset.name == name) {
                Some(dataset) => {
                    let releases = [release(&dataset.shards[0]), release(&shard)];
                    ensure!(
                        releases[0] == releases[1],
                        "{name} has shards of {releases:?}; rekey one release at a time"
                    );
                    dataset.shards.push(shard);
                }
                None => datasets.push(Dataset { name: name.into(), shards: vec![shard], others: Vec::new() }),
            }
        }
        for object in objects.iter().filter(|object| !claimed.contains(object.key.as_str())) {
            let name = dataset_of(&object.key);
            match datasets.iter_mut().find(|dataset| dataset.name == name) {
                Some(dataset) => dataset.others.push(object.clone()),
                None => datasets.push(Dataset { name: name.into(), shards: Vec::new(), others: vec![object.clone()] }),
            }
        }
        for dataset in &mut datasets {
            for (at, shard) in dataset.shards.iter_mut().enumerate() {
                if at % READ_BACK_EVERY == 0 {
                    shard.read_back = ReadBack::Whole;
                }
            }
        }
        Ok(datasets)
    }

    fn read_table(&self, object: &Object, transfers: &mut Transfers, total: &mut RekeyTotal) -> Result<TableFound> {
        let name = file_name(&object.key);
        if name.starts_with(FROZEN) {
            return Ok(TableFound::Keep(Skip::Frozen));
        }
        let footer = transfers.read_footer(object, total)?;
        let schema = footer.schema().clone();
        let Some((_, key)) = schema.column_with_name(KEY) else { return Ok(TableFound::Keep(Skip::NoKey)) };
        if key.data_type() == &key_type() {
            return Ok(TableFound::Keep(Skip::RekeyedBefore));
        }
        let is_archived = [OFFSET, LENGTH].iter().all(|name| schema.column_with_name(name).is_some());
        let files = FILMS.iter().chain(&PICTURES).chain(&[RECORDING]).find_map(|name| schema.index_of(name).ok());
        let form = match files {
            _ if is_archived => Form::Archive,
            Some(root) => Form::Inline(root),
            None => return Ok(TableFound::Keep(Skip::NoFile)),
        };
        let bytes = transfers.read(object, 0..object.size, total)?;
        let mut old_keys = Vec::with_capacity(usize::try_from(footer.metadata().file_metadata().num_rows())?);
        let mask = ProjectionMask::columns(footer.parquet_schema(), [KEY]);
        let reader = ParquetRecordBatchReaderBuilder::new_with_metadata(bytes.clone(), footer.clone());
        for batch in reader.with_projection(mask).build()? {
            if let Some(odd) = read_old_keys(batch?.column(0), &mut old_keys)? {
                return Ok(TableFound::Odd(odd));
            }
        }
        let is_uuid = |name| {
            schema.column_with_name(name).is_some_and(|(_, field)| field.data_type() == &DataType::FixedSizeBinary(16))
        };
        let is_test = object.key.split('/').nth(2) == Some("test");
        let has_none = NAME_COLUMNS.iter().all(|name| schema.column_with_name(name).is_none());
        let naming = match (is_uuid("item") && is_uuid("source"), is_test && has_none) {
            (true, _) => Naming::Named,
            (false, true) => Naming::Withheld,
            (false, false) => {
                bail!("its rows have no item and source yet, which `rewrite_bucket_shards write` makes of the old key")
            }
        };
        Ok(TableFound::Rekey(Table { object: object.clone(), footer, bytes, form, naming, old_keys }))
    }

    /// The archive read, and renamed and proven in memory.
    fn rename_archive(
        &self,
        shard: &Shard,
        scratch: &mut RekeyScratch,
        transfers: &mut Transfers,
        total: &mut RekeyTotal,
    ) -> Result<(Object, Bytes, Bytes)> {
        let object = shard.tar.as_ref().context("its rows lie in an archive that is not there")?;
        let old = transfers.read(object, 0..object.size, total)?;
        let mut renamed = || -> Result<Bytes> {
            walk(&old, &mut scratch.members)?;
            scratch.keys.clear();
            let members: Vec<&[u8]> = scratch.members.iter().map(|member| member.bytes(&old)).collect();
            row_keys_and_fingerprints::sha256_many(&members, &mut scratch.keys)?;
            let new = rename_members(&old, &scratch.members, &scratch.keys)?;
            prove_archive(&old, &new, &scratch.members, &scratch.keys, &mut scratch.hashed)?;
            Ok(new.into())
        };
        let new = renamed().with_context(|| object.key.clone())?;
        Ok((object.clone(), old, new))
    }

    /// Checks the listed fingerprints of the shard's rows against its old file, records their names
    /// in both files to `record`, appends their new names to `renamed`, and returns how many there
    /// are.
    #[allow(clippy::too_many_arguments)]
    fn rename_listed(
        &self,
        key: &str,
        listed: &[(u32, Option<[u8; 16]>)],
        files: [&Bytes; 2],
        row_keys: &[[u8; 32]],
        rows: &mut Vec<usize>,
        record: &mut String,
        renamed: &mut Vec<(u32, u32, NewNames)>,
        place: u32,
        transfers: &mut Transfers,
    ) -> Result<usize> {
        let [old, new] = files;
        rows.clear();
        rows.extend(listed.iter().map(|&(row, _)| row as usize));
        rows.sort_unstable();
        rows.dedup();
        let before = fingerprint_rows_of(ParquetRecordBatchReaderBuilder::try_new(old.clone())?, rows)?;
        // A list fingerprinted elsewhere may still name the row as `v1` has it
        let is_stale = |&(row, fingerprint): &(u32, Option<[u8; 16]>)| {
            let found = before.get(&(row as usize)).map(|name| name.fingerprint.as_bytes());
            fingerprint.is_some_and(|listed| found.is_some_and(|found| found != listed))
        };
        let stale: Vec<usize> = listed.iter().filter(|listed| is_stale(listed)).map(|&(row, _)| row as usize).collect();
        let v1 = match stale.is_empty() {
            true => HashMap::new(),
            false => self.v1_names(key, &stale, transfers).unwrap_or_else(|error| {
                eprintln!("{key}: the fingerprints of {OLD_RELEASE} are not read: {error:#}");
                HashMap::new()
            }),
        };
        let after = fingerprint_rows_of(ParquetRecordBatchReaderBuilder::try_new(new.clone())?, rows)?;
        let mut digits = [0; 64];
        for &row in rows.iter().filter(|row| before.contains_key(row)) {
            let v1_fingerprint = v1.get(&row).and_then(|name| name.fingerprint.as_bytes().try_into().ok());
            let names = NewNames {
                key: row_keys[row],
                fingerprint: after[&row].fingerprint.as_bytes().try_into()?,
                old_fingerprint: before[&row].fingerprint.as_bytes().try_into()?,
                v1_fingerprint,
            };
            parquet_and_tar_shards::write_hex(&names.key, &mut digits);
            let digits = std::str::from_utf8(&digits)?;
            let v1 = v1.get(&row).map_or("-", |name| name.fingerprint.as_str());
            let (old_key, old_fingerprint) = (&before[&row].key, &before[&row].fingerprint);
            writeln!(
                record,
                "{key}\t{row}\t{old_key}\t{old_fingerprint}\t{v1}\t{digits}\t{}",
                after[&row].fingerprint
            )?;
            renamed.push((place, u32::try_from(row)?, names));
        }
        Ok(rows.len())
    }

    /// The names of listed rows of a shard rekeyed before, read from the store as it stands: its
    /// new key, and the fingerprints the row has now and in `v1`.
    fn names_now(&self, shard: &str, rows: &[usize], transfers: &mut Transfers) -> Result<HashMap<usize, NewNames>> {
        let object = transfers.store.find(shard)?.context("it is not there")?;
        let footer = transfers.read_footer(&object, &mut RekeyTotal::default())?;
        let mask = printed_columns(footer.schema(), footer.parquet_schema());
        let pieces = read_pieces(transfers, &object, &footer, &mask, &mut RekeyTotal::default())?;
        let now = fingerprint_rows_of(ParquetRecordBatchReaderBuilder::new_with_metadata(pieces, footer), rows)?;
        let v1 = self.v1_names(shard, rows, transfers)?;
        let mut names = HashMap::with_capacity(now.len());
        for (row, name) in now {
            let key = read_hex(&name.key).with_context(|| format!("row {row} of {shard} has no new key"))?;
            let fingerprint: [u8; 16] = name.fingerprint.as_bytes().try_into()?;
            let v1_fingerprint = v1.get(&row).and_then(|name| name.fingerprint.as_bytes().try_into().ok());
            names.insert(row, NewNames { key, fingerprint, old_fingerprint: fingerprint, v1_fingerprint });
        }
        Ok(names)
    }

    /// The names of these rows in `v1` at the same shard path, where `v1` has the shard.
    fn v1_names(
        &self,
        key: &str,
        rows: &[usize],
        transfers: &mut Transfers,
    ) -> Result<HashMap<usize, row_keys_and_fingerprints::RowFingerprint>> {
        let found = in_release(key, OLD_RELEASE).map(|name| transfers.store.find(&name)).transpose()?;
        let Some(object) = found.flatten() else { return Ok(HashMap::new()) };
        let mut total = RekeyTotal::default();
        let footer = transfers.read_footer(&object, &mut total)?;
        let mask = printed_columns(footer.schema(), footer.parquet_schema());
        let pieces = read_pieces(transfers, &object, &footer, &mask, &mut total)?;
        let mut rows = rows.to_vec();
        rows.sort_unstable();
        rows.dedup();
        fingerprint_rows_of(ParquetRecordBatchReaderBuilder::new_with_metadata(pieces, footer), &rows)
    }

    /// Gives a file that the journal holds the checksum of its bytes as the ETag a folder lacks.
    fn identify(&self, object: &mut Object, store: &Store) -> Result<()> {
        if let Store::Folder { input, .. } = store
            && replaces_in_place(store)
            && self.finished.contains_key(&object.key)
        {
            object.etag = checksum_of(&map(&input.join(&object.key))?);
        }
        Ok(())
    }

    /// Whether the journal holds the object as it stands, which only a store that replaces in place
    /// can say.
    fn is_finished(&self, object: &Object, store: &Store) -> bool {
        replaces_in_place(store) && self.finished.get(&object.key) == Some(&object.etag)
    }

    /// How many of `threads` workers may rekey the dataset's unfinished shards at once under the
    /// ceiling, whichever of them they hold.
    fn count_workers(
        &self,
        dataset: &Dataset,
        store: &Store,
        threads: NonZeroUsize,
        memory: Option<NonZeroU64>,
    ) -> Result<NonZeroUsize> {
        let is_open = |shard: &&Shard| shard.parquets.iter().any(|object| !self.is_finished(object, store));
        let sizes = dataset.shards.iter().filter(is_open).map(|shard| {
            let size: u64 = shard.objects().map(|object| object.size).sum();
            (size, &shard.parquets[0].key)
        });
        let (Some(memory), Some((largest, key))) = (memory, sizes.max()) else { return Ok(threads) };
        let held = COPIES_HELD * largest;
        let fitting = usize::try_from(memory.get() / held.max(1))?;
        let fitting = NonZeroUsize::new(fitting)
            .with_context(|| format!("{key} takes {held} bytes to rekey, over the {memory} of `--memory`"))?;
        Ok(fitting.min(threads))
    }

    fn write_journal(&self, journal: &mut File, key: &str, old: Option<&Object>, stored: &Stored) -> Result<()> {
        let now = DateTime::from(SystemTime::now()).fmt(DateTimeFormat::DateTime)?;
        let (old_size, old_etag) = old.map_or((0, "-"), |old| (old.size, old.etag.as_str()));
        let line = format!(
            "{now}\t{key}\t{old_size}\t{old_etag}\t{}\t{}\t{}\t{}\n",
            stored.size, stored.etag, stored.checksum, stored.sent
        );
        append_lines(journal, &line)
    }

    /// Rekeys the shard, or nothing of it, adds to the worker the Parquet files with new keys and
    /// the new names of their listed rows, and returns a line for each of its objects.
    fn rekey(
        &self,
        shard: &Shard,
        worker: &mut RekeyWorker,
        names: &ShardNames,
        listed_rows: &ListedRows,
    ) -> Result<(RekeyTotal, String)> {
        let RekeyWorker { transfers, scratch, rekeyed, renamed: listed_names, kept, journal, renamed_rows, .. } =
            worker;
        let (mut total, mut lines) = (RekeyTotal::default(), String::new());
        let mut tables = Vec::with_capacity(shard.parquets.len());
        for object in &shard.parquets {
            if self.is_finished(object, &transfers.store) {
                writeln!(lines, "{}\tfinished before", object.key)?;
                total.finished += 1;
                rekeyed.push(object.key.clone());
                continue;
            }
            match self.read_table(object, transfers, &mut total).with_context(|| object.key.clone())? {
                TableFound::Rekey(table) => tables.push(table),
                TableFound::Keep(skip) => {
                    writeln!(lines, "{}\tskipped\t{}", object.key, skip.reason())?;
                    total.skip(skip);
                    match skip {
                        Skip::RekeyedBefore => rekeyed.push(object.key.clone()),
                        _ => kept.extend(names.get(&object.key)),
                    }
                }
                TableFound::Odd(key) => {
                    writeln!(lines, "{}\tskipped\t{}, as {key}", object.key, Skip::OddKey.reason())?;
                    total.skip(Skip::OddKey);
                    kept.extend(names.get(&object.key));
                }
            }
        }
        let archive = match tables.iter().any(|table| matches!(table.form, Form::Archive)) {
            true => Some(self.rename_archive(shard, scratch, transfers, &mut total)?),
            false => None,
        };
        if let (None, Some(tar)) = (&archive, &shard.tar) {
            match total.finished == shard.parquets.len() {
                true => {
                    writeln!(lines, "{}\tfinished before", tar.key)?;
                    total.finished += 1;
                }
                false => {
                    let skip = Skip::of(&tar.key, Skip::KeptWithShard);
                    writeln!(lines, "{}\tskipped\t{}", tar.key, skip.reason())?;
                    total.skip(skip);
                }
            }
        }
        if tables.is_empty() {
            return Ok((total, lines));
        }
        scratch.named.clear();
        scratch.named.resize(scratch.members.len(), false);

        // Everything is proven and recorded before anything is replaced
        let mut renamed = String::new();
        let mut replaced = Vec::with_capacity(tables.len());
        for mut table in tables {
            let mut proposed = Vec::new();
            let mut rekey = || -> Result<(Bytes, usize)> {
                scratch.row_keys.clear();
                match table.form {
                    Form::Archive => keys_by_members(&table, scratch)?,
                    Form::Inline(root) => {
                        let mask = ProjectionMask::roots(table.footer.parquet_schema(), [root]);
                        let reader = ParquetRecordBatchReaderBuilder::new_with_metadata(
                            table.bytes.clone(),
                            table.footer.clone(),
                        );
                        for batch in reader.with_projection(mask).build()? {
                            hash_files(batch?.column(0), &mut scratch.row_keys)?;
                        }
                    }
                }
                let target = key_target(&table.footer)?;
                let new = rewrite_keys(&table.bytes, &table.footer, &target, &scratch.row_keys)?;
                prove_keys(&table.bytes, &table.footer, &target, &new, &scratch.row_keys)?;
                let key = &table.object.key;
                let place = names.get(key).context("a shard has no number")?;
                let listed = match listed_rows.get(&place) {
                    Some(listed) => self.rename_listed(
                        key,
                        listed,
                        [&table.bytes, &new],
                        &scratch.row_keys,
                        &mut scratch.listed,
                        &mut renamed,
                        &mut proposed,
                        place,
                        transfers,
                    )?,
                    None => 0,
                };
                Ok((new, listed))
            };
            let (new, listed) = rekey().with_context(|| table.object.key.clone())?;
            // What is read back after a write takes the place of the old bytes
            table.bytes = Bytes::new();
            replaced.push((table, new, listed, proposed));
        }
        if let Some(file) = renamed_rows {
            append_lines(file, &renamed)?;
        }

        if let Some((object, old, new)) = archive {
            let unnamed = scratch.named.iter().filter(|named| !**named).count();
            let members = scratch.members.len();
            // An archive renamed before still has to reach an output folder of its own
            let is_renamed = new == old && replaces_in_place(&transfers.store);
            drop(old);
            if is_renamed {
                writeln!(lines, "{}\trenamed before\t{members} members", object.key)?;
            } else {
                let stored = transfers.put(&object.key, new, Some(&object), shard.read_back, &mut total);
                self.write_journal(journal, &object.key, Some(&object), &stored.with_context(|| object.key.clone())?)?;
                writeln!(lines, "{}\trenamed\t{members} members\t{unnamed} named by no row read here", object.key)?;
            }
            total += RekeyTotal { archives: 1, members, unnamed, ..RekeyTotal::default() };
        }
        for (table, new, listed, proposed) in replaced {
            let key = &table.object.key;
            let stored = transfers.put(key, new, Some(&table.object), shard.read_back, &mut total);
            self.write_journal(journal, key, Some(&table.object), &stored.with_context(|| key.clone())?)?;
            listed_names.extend(proposed);
            let rows = table.old_keys.len();
            let outcome = match table.naming {
                Naming::Named => "rekeyed",
                Naming::Withheld => "rekeyed, withheld rows without names",
            };
            writeln!(lines, "{key}\t{outcome}\t{rows} rows\t{listed} listed")?;
            total += RekeyTotal { rekeyed: 1, rows, ..RekeyTotal::default() };
            rekeyed.push(key.clone());
        }
        Ok((total, lines))
    }
}

/// One line of what became of a dataset's objects, and at what cost.
fn print_dataset(name: &str, objects: usize, total: &RekeyTotal, seconds: f64) -> Result<()> {
    let mut skipped = String::new();
    for (skip, count) in SKIPS.iter().zip(total.skipped).filter(|(_, count)| *count > 0) {
        write!(skipped, "{}{} {count}", if skipped.is_empty() { ": " } else { ", " }, skip.reason())?;
    }
    let rate = (total.read + total.sent) as f64 / seconds.max(1e-3) / 1e6;
    println!(
        "{name}\t{objects} objects\trekeyed {} Parquet files of {} rows\trenamed {} archives of {} members\t\
         finished before {}\trefused {}\tskipped {}{skipped}\t{} shards without {OLD_RELEASE}\tread {} bytes\t\
         sent {} bytes\t{seconds:.0} s\t{rate:.0} MB/s\tpeak memory {}",
        total.rekeyed,
        total.rows,
        total.archives,
        total.members,
        total.finished,
        total.refused,
        total.skipped.iter().sum::<usize>(),
        total.without_v1,
        total.read,
        total.sent,
        worker_pools_and_footprint::peak_memory()?
    );
    Ok(())
}

/// A start in seconds as whole milliseconds, the nearest with halves up, as `rewrite_bucket_shards
/// write` names a clip; none for a start that is negative or not finite.
fn milliseconds(seconds: f64) -> Option<u64> {
    let milliseconds = (seconds * 1000.0).round();
    (seconds >= 0.0 && milliseconds < u64::MAX as f64).then_some(milliseconds as u64)
}

/// The same shard in another release.
fn in_release(shard: &str, release: &str) -> Option<String> {
    let (dataset, rest) = shard.split_once('/')?;
    let (_, file) = rest.split_once('/')?;
    Some(format!("{dataset}/{release}/{file}"))
}

/// The chunks of these columns of a shard, read from the store and nothing else of it.
fn read_pieces(
    transfers: &mut Transfers,
    object: &Object,
    footer: &ArrowReaderMetadata,
    mask: &ProjectionMask,
    total: &mut RekeyTotal,
) -> Result<Pieces> {
    let chunks = footer.metadata().row_groups().iter().flat_map(|group| group.columns().iter().enumerate());
    let ranges = chunks.filter(|(at, _)| mask.leaf_included(*at)).map(|(_, chunk)| chunk.byte_range());
    let ranges: Vec<Range<u64>> = ranges.map(|(start, length)| start..start + length).collect();
    transfers.read_ranges(object, &ranges, total)
}

/// These columns of a shard, read from the store through only their chunks.
fn read_columns(
    transfers: &mut Transfers,
    object: &Object,
    footer: &ArrowReaderMetadata,
    roots: &[usize],
    total: &mut RekeyTotal,
) -> Result<ParquetRecordBatchReader> {
    let mask = ProjectionMask::roots(footer.parquet_schema(), roots.iter().copied());
    let pieces = read_pieces(transfers, object, footer, &mask, total)?;
    Ok(ParquetRecordBatchReaderBuilder::new_with_metadata(pieces, footer.clone()).with_projection(mask).build()?)
}

/// The `key` of every row of a shard.
fn read_keys(transfers: &mut Transfers, object: &Object, total: &mut RekeyTotal) -> Result<Keys> {
    let footer = transfers.read_footer(object, total)?;
    let mut keys = Keys::default();
    for batch in read_columns(transfers, object, &footer, &[footer.schema().index_of(KEY)?], total)? {
        keys.extend(batch?.column(0))?;
    }
    Ok(keys)
}

/// A Parquet file of the run: its name, and how many rows it holds.
struct ShardName {
    name: String,
    rows: u64,
}

/// The Parquet files of the run by number, which lists name their rows by.
#[derive(Default)]
struct ShardNames {
    shards: Vec<ShardName>,
    places: HashMap<String, u32>,
}

impl ShardNames {
    fn add(&mut self, name: &str) -> Result<u32> {
        if let Some(&at) = self.places.get(name) {
            return Ok(at);
        }
        let at = u32::try_from(self.shards.len())?;
        self.shards.push(ShardName { name: name.into(), rows: 0 });
        self.places.insert(name.into(), at);
        Ok(at)
    }

    fn get(&self, name: &str) -> Option<u32> {
        self.places.get(name).copied()
    }

    fn name(&self, at: u32) -> &str {
        &self.shards[at as usize].name
    }

    fn place(&self, at: u32, row: u32) -> Place<'_> {
        let shard = &self.shards[at as usize];
        Place { shard: &shard.name, row: u64::from(row), rows: shard.rows }
    }
}

/// A listed row's new names, once its shard is rekeyed, and the fingerprints it had before: in
/// `v4`, and in `v1` where a list gave another.
#[derive(Clone, Copy)]
struct NewNames {
    key: [u8; 32],
    fingerprint: [u8; 16],
    old_fingerprint: [u8; 16],
    v1_fingerprint: Option<[u8; 16]>,
}

impl NewNames {
    /// Whether a listed fingerprint is one the row had, in `v4` or in `v1`.
    fn is_named_by(&self, listed: &str) -> bool {
        let listed = listed.as_bytes();
        listed == self.old_fingerprint || self.v1_fingerprint.is_some_and(|v1| listed == v1)
    }
}

/// The rows that lists name in each Parquet file, by its number, with their listed fingerprints.
type ListedRows = HashMap<u32, Vec<(u32, Option<[u8; 16]>)>>;

/// What an earlier run of the pass recorded of a listed row before it replaced its shard: its old
/// key, where the record says, and its names.
struct RenamedRow {
    old_key: Option<[u8; 16]>,
    names: NewNames,
}

/// The records of earlier runs, by shard and row.
type RenamedRows = HashMap<String, HashMap<u32, RenamedRow>>;

/// Adds the rows that one file of an earlier run names, as `shard, row, old key, old fingerprint,
/// v1 fingerprint, new key, new fingerprint`, or as runs before the old key and `v1` were recorded
/// wrote them, without both.
fn read_renamed_rows(text: &str, records: &mut RenamedRows) -> Result<()> {
    for line in text.lines() {
        let count = line.split('\t').count();
        ensure!(
            count == 5 || count == 7,
            "a recorded row has {count} fields, as no record of `rekey` does; give each verb its own state folder"
        );
        let mut fields = line.split('\t');
        let mut next = || fields.next().context("a recorded row is short");
        let (shard, row) = (next()?, next()?);
        let old_key = if count == 7 { Some(next()?) } else { None };
        let old = next()?;
        let v1 = if count == 7 { Some(next()?) } else { None };
        let (key, new) = (next()?, next()?);
        let names = NewNames {
            key: read_hex(key).context("a recorded row has no new key")?,
            fingerprint: new.as_bytes().try_into()?,
            old_fingerprint: old.as_bytes().try_into()?,
            v1_fingerprint: v1.and_then(|v1| v1.as_bytes().try_into().ok()),
        };
        let old_key = old_key.and_then(|key| key.as_bytes().try_into().ok());
        let rows = match records.get_mut(shard) {
            Some(rows) => rows,
            None => records.entry(shard.into()).or_default(),
        };
        rows.insert(row.parse()?, RenamedRow { old_key, names });
    }
    Ok(())
}

/// Where a list came from, and so where it is written again.
enum Origin {
    Folder,
    Store(Object),
}

/// Where a listed row or test picture is: not found yet, at a row of a numbered file, kept as it
/// is, or refused for a reason.
enum Located {
    Pending,
    At(u32, u32),
    /// In a dataset without keys, or a line without a test picture.
    Kept,
    /// Its old key is in no `v4` shard of the dataset it names, so its row is gone.
    Dropped,
    Refused(String),
}

/// A list the run renames: as it was read, where it came from, and where each of its rows and their
/// test pictures are.
struct Listed {
    list: List,
    origin: Origin,
    located: Vec<Located>,
    tests: Vec<Located>,
    /// Of its rows and test pictures, how many no dataset has found yet.
    pending: usize,
}

/// What found the shards and rows of one dataset before it is rekeyed.
struct Finder<'run> {
    names: &'run ShardNames,
    old: &'run OldKeys,
}

/// An old key, and the start in milliseconds that a clip's `key@start_time` adds.
type Clip<'list> = (&'list str, Option<u64>);

fn clip_of(listed: &str) -> Result<Clip<'_>, String> {
    let Some((key, start)) = listed.split_once('@') else { return Ok((listed, None)) };
    match start.parse::<f64>().ok().and_then(milliseconds) {
        Some(start) => Ok((key, Some(start))),
        None => Err(format!("its clip {listed} has no start")),
    }
}

impl Finder<'_> {
    /// A row whose old key is in no file: gone, unless a file rekeyed before may still hold it.
    fn gone(&self, listed: &str) -> Located {
        match self.old.has_unknown {
            true => {
                Located::Refused(format!("its key {listed} may be in a shard rekeyed before with no {OLD_RELEASE}"))
            }
            false => Located::Dropped,
        }
    }

    /// Whether the row starts where a clip named by `key@start_time` does, or no start is named.
    fn starts_at(&self, place: u32, row: u32, start: Option<u64>) -> bool {
        let starts = || self.old.starts.get(&place).and_then(|starts| starts.get(row as usize)).copied();
        start.is_none_or(|start| starts() == Some(start))
    }

    /// Every file and row that has the old key.
    fn with_key(&self, key: [u8; 16]) -> impl Iterator<Item = (u32, u32)> {
        let found = &self.old.by_key[self.old.by_key.partition_point(|(old, ..)| *old < key)..];
        found.iter().take_while(move |(old, ..)| *old == key).map(|&(_, place, row)| (place, row))
    }

    /// The one row of the dataset that an old key names, or a clip's `key@start_time`.
    fn by_key(&self, (listed, start): Clip) -> Option<Located> {
        let Ok(key) = <[u8; 16]>::try_from(listed.as_bytes()) else { return None };
        let mut found = self.with_key(key).filter(|&(place, row)| self.starts_at(place, row, start));
        match (found.next(), found.next()) {
            (Some((place, row)), None) => Some(Located::At(place, row)),
            (Some(_), Some(_)) => {
                Some(Located::Refused(format!("its key {listed} names several rows; name its shard too")))
            }
            (None, _) => None,
        }
    }

    /// The one row of these files that holds the key, or the clip's `key@start_time`.
    fn in_files(&self, is_one: impl Fn(u32) -> bool, (listed, start): Clip) -> Result<(u32, u32), usize> {
        let digits = <[u8; 16]>::try_from(listed.as_bytes()).ok();
        // Only `by_key` has rows an earlier run recorded, only `by_shard` keys of other lengths
        let others = self.old.by_shard.iter().filter(|(place, _)| digits.is_none() && is_one(**place));
        // A row past the last that a `u32` counts is one that no list names
        let others =
            others.flat_map(|(&place, keys)| keys.iter().zip(0..=u32::MAX).map(move |(key, row)| (place, row, key)));
        let others = others.filter(|(_, _, key)| key.bytes == listed.as_bytes()).map(|(place, row, _)| (place, row));
        let rows = digits.into_iter().flat_map(|key| self.with_key(key)).chain(others);
        let mut rows = rows.filter(|&(place, row)| is_one(place) && self.starts_at(place, row, start));
        match (rows.next(), rows.next()) {
            (Some(found), None) => Ok(found),
            (found, more) => Err(usize::from(found.is_some()) + usize::from(more.is_some())),
        }
    }
}

impl Listed {
    /// A list kept under a dataset names that dataset's rows by old key.
    fn own_dataset(&self) -> Option<&str> {
        match &self.origin {
            Origin::Store(object) => Some(dataset_of(&object.key)),
            Origin::Folder => None,
        }
    }

    /// Whether the rows it names may be in any dataset, so it waits for all.
    fn waits_for_every_dataset(&self) -> bool {
        let is_unnamed =
            !self.list.has(Column::Shard) && !self.list.has(Column::Dataset) && self.own_dataset().is_none();
        is_unnamed || self.list.has(Column::TestKey)
    }

    /// The dataset the line names, by its shard or its own column.
    fn named_dataset(&self, line: usize) -> Option<&str> {
        let shard = self.list.value(line, Column::Shard).map(dataset_of);
        shard.or(self.list.value(line, Column::Dataset)).or(self.own_dataset())
    }

    /// Where the line's row is in the dataset, or nothing if it is not this dataset's.
    fn locate(&self, line: usize, finder: &Finder) -> Option<Located> {
        let refuse = |why: String| Some(Located::Refused(why));
        let list = &self.list;
        // A dataset without keys holds only the rows that name it
        if !finder.old.has_keys {
            return self.named_dataset(line).map(|_| Located::Kept);
        }
        let listed_key = list.value(line, Column::Key);
        if listed_key.is_some_and(|key| key.len() == 64 && key.bytes().all(|digit| digit.is_ascii_hexdigit())) {
            return refuse("its key is a new one already".into());
        }
        let clip = match listed_key.map(clip_of).transpose() {
            Ok(clip) => clip,
            Err(why) => return refuse(why),
        };
        let shard = list.value(line, Column::Shard);
        // `v4` began as a copy of `v1`, so a shard a list names in `v1` holds the same rows in `v4`
        let place = shard.and_then(|shard| match shard.split('/').nth(1) {
            Some(NEW_RELEASE) => finder.names.get(shard),
            Some(OLD_RELEASE) => in_release(shard, NEW_RELEASE).and_then(|shard| finder.names.get(&shard)),
            _ => None,
        });
        match (shard, place) {
            (Some(shard), Some(place)) => {
                let keys = finder.old.by_shard.get(&place);
                if list.has(Column::Row) {
                    let Some(row) = list.value(line, Column::Row).and_then(|row| row.parse::<u32>().ok()) else {
                        return refuse("it names no row".into());
                    };
                    let found = keys.map(|keys| ((row as usize) < keys.len()).then(|| keys.get(row as usize)));
                    if let (Some(listed), Some((key, start)), Some(found)) = (listed_key, clip, found)
                        && found
                            .is_none_or(|found| found.bytes != key.as_bytes() || !finder.starts_at(place, row, start))
                    {
                        return refuse(format!("it lists key {listed}, and row {row} of {shard} has {found:?}"));
                    }
                    return Some(Located::At(place, row));
                }
                let (Some(listed), Some(clip)) = (listed_key, clip) else {
                    return refuse("it names no row and no key".into());
                };
                // A row withheld from its training shard stands in a record of the same dataset
                let is_record = |place| {
                    let name = finder.names.name(place);
                    name.split('/').nth(2) == Some("test") && file_name(name).starts_with("excluded")
                };
                // Only a key that names no row of its shard is looked for in the records
                let found = match finder.in_files(|at| at == place, clip) {
                    Err(0) => finder.in_files(is_record, clip),
                    found => found,
                };
                match found {
                    Ok((place, row)) => Some(Located::At(place, row)),
                    Err(0) => Some(finder.gone(listed)),
                    Err(_) => refuse(format!("its key {listed} names several rows of {shard} or its records")),
                }
            }
            // A shard not in `v4`, as one of a deleted release, leaves the key to find the row
            (Some(shard), None) => match (listed_key, clip) {
                (Some(listed), Some(clip)) => finder.by_key(clip).or_else(|| Some(finder.gone(listed))),
                _ => refuse(format!("{shard} is no shard of {NEW_RELEASE}")),
            },
            (None, _) => {
                let (Some(listed), Some(clip)) = (listed_key, clip) else {
                    return refuse("it names no row and no key".into());
                };
                let is_named = self.named_dataset(line).is_some();
                finder.by_key(clip).or_else(|| is_named.then(|| finder.gone(listed)))
            }
        }
    }

    /// Why the line's fingerprint names no row: it is neither 16 digits nor the mark of a row that
    /// its list did not fingerprint.
    fn fingerprint_fault(&self, line: usize) -> Option<String> {
        let fingerprint = self.list.value(line, Column::Fingerprint).filter(|fingerprint| *fingerprint != UNPRINTED);
        let is_unprinted = self.list.value(line, Column::Fingerprint) == Some(UNPRINTED);
        let is_fault = self.list.has(Column::Fingerprint)
            && !is_unprinted
            && fingerprint.is_none_or(|fingerprint| fingerprint.len() != 16);
        is_fault.then(|| format!("its fingerprint {fingerprint:?} is not 16 hexadecimal digits"))
    }

    /// Where the line's test picture is in the dataset, by its old key, or nothing if not here.
    fn locate_test(&self, line: usize, finder: &Finder) -> Option<Located> {
        let listed = self.list.value(line, Column::TestKey).filter(|listed| !listed.is_empty())?;
        clip_of(listed).map_or_else(|why| Some(Located::Refused(why)), |clip| finder.by_key(clip))
    }
}

/// Copies the `.claim` files beside a list to beside where it is written again, as they are.
fn copy_claims(list: &Path, output: &Path) -> Result<()> {
    let (Some(from), Some(to)) = (list.parent(), output.parent()) else { return Ok(()) };
    for entry in fs::read_dir(from)? {
        let path = entry?.path();
        if path.extension().is_some_and(|extension| extension == "claim") {
            fs::copy(&path, to.join(path.file_name().context("a claim has no name")?))?;
        }
    }
    Ok(())
}

/// Moves what a dataset found of a line into where the line is, refusing one found in two, and says
/// whether it was pending before.
fn found_again(located: &mut Located, found: Option<Located>) -> bool {
    let Some(found) = found else { return false };
    let was_pending = matches!(located, Located::Pending);
    *located = match (&*located, found) {
        (Located::Refused(_), _) => return false,
        (Located::At(..), Located::At(..)) => Located::Refused("its key names rows in several datasets".into()),
        (_, found) => found,
    };
    was_pending
}

/// The lines of the lists by the datasets that may hold them, sorted once when the lists are read.
#[derive(Default)]
struct LinesByDataset {
    /// By the dataset that a line's shard, its own column or its list names, its list and line.
    named: HashMap<String, Vec<(u32, u32)>>,
    /// Lines that name no dataset, which any may hold.
    anywhere: Vec<(u32, u32)>,
    /// Lines with a test picture, which any dataset may hold.
    tests: Vec<(u32, u32)>,
}

impl LinesByDataset {
    /// Sorts the lines, and refuses those whose fingerprint is none.
    fn of(lists: &mut [Option<Listed>]) -> Result<Self> {
        let mut lines_by_dataset = Self::default();
        for (at, listed) in lists.iter_mut().enumerate() {
            let Some(listed) = listed else { continue };
            let at = u32::try_from(at)?;
            for line in 0..listed.located.len() {
                let slot = (at, u32::try_from(line)?);
                if let Some(why) = listed.fingerprint_fault(line) {
                    listed.pending -= usize::from(found_again(&mut listed.located[line], Some(Located::Refused(why))));
                    continue;
                }
                match listed.named_dataset(line) {
                    Some(dataset) => match lines_by_dataset.named.get_mut(dataset) {
                        Some(lines) => lines.push(slot),
                        None => _ = lines_by_dataset.named.insert(dataset.into(), vec![slot]),
                    },
                    None => lines_by_dataset.anywhere.push(slot),
                }
                if matches!(listed.tests.get(line), Some(Located::Pending)) {
                    lines_by_dataset.tests.push(slot);
                }
            }
        }
        Ok(lines_by_dataset)
    }
}

/// The old keys of a dataset's Parquet files by their numbers, where each old key stands, and
/// whether any of its files has a key at all.
#[derive(Default)]
struct OldKeys {
    by_shard: HashMap<u32, Keys>,
    /// Each 16-byte old key with its file and row, sorted.
    by_key: Vec<([u8; 16], u32, u32)>,
    /// The start of each clip in milliseconds, as `rewrite_bucket_shards write` rounds it, where a
    /// file has them.
    starts: HashMap<u32, Vec<u64>>,
    has_keys: bool,
    /// Whether a file was rekeyed before with no `v1` to tell its old keys, so a key not found may
    /// still be in it.
    has_unknown: bool,
}

/// A Parquet file's old keys, if it holds any, and how they stand to `v1`.
struct OldKeysOf {
    keys: Option<Keys>,
    starts: Option<Vec<u64>>,
    v1: V1,
    rows: u64,
}

/// How a Parquet file's old keys stand to `v1`'s at the same path.
#[derive(Clone, Copy)]
enum V1 {
    Matches,
    Absent,
    /// The file holds no old keys to check.
    Unused,
}

/// When lists are written: once all that they name is rekeyed, or at the end, whatever is left.
#[derive(Clone, Copy, PartialEq)]
enum ListsToWrite {
    Complete,
    All,
}

/// What the run learned of the rows that lists name.
struct RekeyedRows<'run> {
    names: &'run ShardNames,
    renamed: &'run HashMap<(u32, u32), NewNames>,
    /// The Parquet files that keep their keys, by their numbers.
    kept: &'run HashSet<u32>,
}

impl RekeyedRows<'_> {
    /// The new names of a row, nothing where its shard keeps its keys, or why it has none.
    fn new_names(&self, place: u32, row: u32, listed_fingerprint: Option<&str>) -> Result<Option<NewNames>, String> {
        let shard = self.names.name(place);
        let new = match self.renamed.get(&(place, row)) {
            Some(new) => new,
            None if self.kept.contains(&place) => return Ok(None),
            None => return Err(format!("row {row} of {shard} was not rekeyed")),
        };
        match listed_fingerprint {
            Some(listed) if !new.is_named_by(listed) => Err(format!(
                "its fingerprint {listed} is that of row {row} of {shard} neither in {NEW_RELEASE} nor in {OLD_RELEASE}"
            )),
            _ => Ok(Some(*new)),
        }
    }
}

impl RekeyPass {
    /// The old keys of a Parquet file, checked against `v1`: what `v4` holds before the rekey, or
    /// what `v1` holds where `v4` holds new keys already.
    fn old_keys_of(&self, object: &Object, transfers: &mut Transfers, total: &mut RekeyTotal) -> Result<OldKeysOf> {
        let footer = transfers.read_footer(object, total)?;
        let rows = u64::try_from(footer.metadata().file_metadata().num_rows())?;
        let Ok(key) = footer.schema().index_of(KEY) else {
            return Ok(OldKeysOf { keys: None, starts: None, v1: V1::Unused, rows });
        };
        let mut keys = Keys::default();
        for batch in read_columns(transfers, object, &footer, &[key], total)? {
            keys.extend(batch?.column(0))?;
        }
        let starts = match footer.schema().index_of(START) {
            Ok(start) => {
                let mut starts = Vec::with_capacity(usize::try_from(rows)?);
                for batch in read_columns(transfers, object, &footer, &[start], total)? {
                    let seconds = cast(batch?.column(0), &DataType::Float64)?;
                    let seconds = seconds.as_primitive::<Float64Type>();
                    starts.extend(seconds.iter().map(|start| start.and_then(milliseconds).unwrap_or(u64::MAX)));
                }
                Some(starts)
            }
            Err(_) => None,
        };
        let is_hashed = |key: row_keys_and_fingerprints::Key| {
            key.form == KeyForm::Text && key.bytes.len() == 16 && key.bytes.iter().all(u8::is_ascii_hexdigit)
        };
        let (is_old, is_new) = (keys.iter().all(is_hashed), keys.iter().all(|key| key.form == KeyForm::Digest));
        let is_checked = (is_old || is_new) && !file_name(&object.key).starts_with(FROZEN);
        let v1 = match in_release(&object.key, OLD_RELEASE) {
            Some(name) if is_checked => transfers.store.find(&name)?,
            _ => None,
        };
        let (keys, v1) = match (is_old, is_new, v1) {
            (true, _, Some(v1)) => {
                let before = read_keys(transfers, &v1, total)?;
                let differs = (0..keys.len().max(before.len()))
                    .find(|&row| row >= keys.len() || row >= before.len() || keys.get(row) != before.get(row));
                if let Some(row) = differs {
                    bail!(
                        "row {row} of {} has another key than {} has, or the two have other rows",
                        object.key,
                        v1.key
                    );
                }
                (Some(keys), V1::Matches)
            }
            (true, _, None) if is_checked => (Some(keys), V1::Absent),
            (false, true, Some(v1)) => {
                let before = read_keys(transfers, &v1, total)?;
                // Its rows are told apart by their places alone, now that its keys are new
                ensure!(
                    before.len() == keys.len(),
                    "{} was rekeyed before and has {} rows, and {} has {}",
                    object.key,
                    keys.len(),
                    v1.key,
                    before.len()
                );
                (Some(before), V1::Matches)
            }
            (false, true, None) => (None, V1::Absent),
            _ => (Some(keys), V1::Unused),
        };
        Ok(OldKeysOf { keys, starts, v1, rows })
    }

    /// Whether any `v4` shard of a dataset outside the run has a `key` column, read from footers.
    fn has_keys(&self, dataset: &str, transfers: &mut Transfers) -> Result<bool> {
        for object in transfers.store.list(&format!("{dataset}/{NEW_RELEASE}/"))? {
            if is_shard(&object.key)
                && transfers.read_footer(&object, &mut RekeyTotal::default())?.schema().column_with_name(KEY).is_some()
            {
                return Ok(true);
            }
        }
        Ok(false)
    }

    /// Writes each list that is ready: with the new names of its rows where every one is found and
    /// rekeyed or kept, and else the reasons beside it. Returns how many rows it refused.
    fn write_lists(
        &self,
        lists: &mut [Option<Listed>],
        found: &RekeyedRows,
        which: ListsToWrite,
        transfers: &mut Transfers,
        journal: &mut File,
    ) -> Result<usize> {
        let mut refused = 0;
        for unwritten in lists {
            let is_ready = |listed: &&mut Listed| {
                which == ListsToWrite::All || listed.pending == 0 && !listed.waits_for_every_dataset()
            };
            let Some(listed) = unwritten.as_mut().filter(is_ready) else { continue };
            let decide = |line: usize| {
                let listed_fingerprint =
                    listed.list.value(line, Column::Fingerprint).filter(|listed| *listed != UNPRINTED);
                let (new, place) = match &listed.located[line] {
                    Located::Pending => return Decision::Refuse("it is in no dataset of this run".into()),
                    Located::Refused(why) => return Decision::Refuse(why.clone()),
                    Located::Dropped => return Decision::Drop,
                    Located::Kept => (None, None),
                    Located::At(place, row) => match found.new_names(*place, *row, listed_fingerprint) {
                        Ok(new) => (new, Some(found.names.place(*place, *row))),
                        Err(why) => return Decision::Refuse(why),
                    },
                };
                let test = match listed.tests.get(line) {
                    None | Some(Located::Kept) => None,
                    Some(Located::Pending | Located::Dropped) => {
                        return Decision::Refuse("its test_key is in no dataset of this run".into());
                    }
                    Some(Located::Refused(why)) => return Decision::Refuse(format!("its test_key: {why}")),
                    Some(Located::At(place, row)) => match found.new_names(*place, *row, None) {
                        Ok(new) => new.map(|new| NewKey::new(new.key, new.fingerprint)),
                        Err(why) => return Decision::Refuse(format!("its test_key: {why}")),
                    },
                };
                let new = new.map(|new| NewKey::new(new.key, new.fingerprint));
                Decision::Replace(Replacement { new, place, test })
            };
            let columns = match listed.origin {
                Origin::Folder => Columns::Gained,
                Origin::Store(_) => Columns::InPlace,
            };
            let output = self.state.join(LISTS).join(relative(&listed.list.path)?);
            match (listed.list.render(decide, columns)?, &listed.origin) {
                (Rendered::Written { bytes, kept, kept_tests, dropped }, Origin::Folder) => {
                    write_whole(&output, &bytes)?;
                    transfers.footprint.written += bytes.len() as u64;
                    copy_claims(&listed.list.path, &output)?;
                    let (path, lines) = (listed.list.path.display(), listed.list.lines());
                    println!(
                        "{path}\twritten\t{} rows kept\t{dropped} dropped, their rows are gone\t\
                         {kept} kept as they were, their shards keep their keys\t{kept_tests} test pictures kept\t{}",
                        lines - dropped,
                        output.display()
                    );
                }
                (Rendered::Written { bytes, dropped, .. }, Origin::Store(object)) => {
                    let bytes = Bytes::from(bytes);
                    let proven = listed.list.prove(&bytes, decide);
                    proven.with_context(|| format!("{} is not replaced", object.key))?;
                    // A rerun knows by this copy a list replaced with no line in the journal
                    write_whole(&output, &bytes)?;
                    File::open(&output)?.sync_all()?;
                    let stored =
                        transfers.put(&object.key, bytes, Some(object), ReadBack::Whole, &mut RekeyTotal::default())?;
                    self.write_journal(journal, &object.key, Some(object), &stored)?;
                    let lines = listed.list.lines();
                    println!(
                        "{}\treplaced\t{} rows kept\t{dropped} dropped, their rows are gone",
                        object.key,
                        lines - dropped
                    );
                }
                (Rendered::Refused { count, reasons }, _) => {
                    let name = output.file_name().context("a list has no name")?.to_string_lossy();
                    let path = output.with_file_name(format!("{name}.refused.tsv"));
                    write_whole(&path, format!("line\twhy\n{reasons}").as_bytes())?;
                    let (list, lines) = (listed.list.path.display(), listed.list.lines());
                    println!("{list}\trefused\t{count} of {lines} rows\t{}", path.display());
                    refused += count;
                }
            }
            *unwritten = None;
        }
        Ok(refused)
    }

    /// The lists given, read from their folders or from the store; one that is not tab-separated
    /// or Parquet, or does not parse, is refused whole and named. Returns them, and how many were
    /// refused.
    fn read_lists(
        &self,
        transfers: &mut Transfers,
        paths: &[PathBuf],
        bucket: Option<&str>,
        journal: &mut File,
    ) -> Result<(Vec<Option<Listed>>, usize)> {
        let (mut lists, mut refused) = (Vec::with_capacity(paths.len()), 0);
        for path in paths {
            let mut read = || -> Result<Option<(List, Origin)>> {
                let given = path.to_str().context("its path is not UTF-8")?;
                match given.strip_prefix("s3://").and_then(|rest| rest.split_once('/')) {
                    Some((name, key)) => {
                        ensure!(bucket.is_none_or(|bucket| bucket == name), "it is not in the bucket of this run");
                        let mut object = transfers.store.find(key)?.context("it is not there")?;
                        self.identify(&mut object, &transfers.store)?;
                        if self.is_finished(&object, &transfers.store) {
                            return Ok(None);
                        }
                        let bytes = transfers.read(&object, 0..object.size, &mut RekeyTotal::default())?;
                        let written = self.state.join(LISTS).join(relative(Path::new(key))?);
                        if replaces_in_place(&transfers.store) && written.exists() && fs::read(written)? == bytes {
                            let checksum = checksum_of(&bytes);
                            let stored = Stored { etag: object.etag, checksum, size: object.size, sent: 0 };
                            self.write_journal(journal, key, None, &stored)?;
                            return Ok(None);
                        }
                        Ok(Some((List::parse(Path::new(key), bytes)?, Origin::Store(object))))
                    }
                    None => {
                        let bytes = Bytes::from(fs::read(path)?);
                        transfers.footprint.read += bytes.len() as u64;
                        Ok(Some((List::parse(path, bytes)?, Origin::Folder)))
                    }
                }
            };
            let (list, origin) = match read() {
                Ok(Some(read)) => read,
                Ok(None) => {
                    println!("{}\tfinished before", path.display());
                    continue;
                }
                Err(error) => {
                    println!("{}\trefused whole\t{error:#}", path.display());
                    refused += 1;
                    continue;
                }
            };
            let located = std::iter::repeat_with(|| Located::Pending).take(list.lines()).collect();
            let tests = match list.has(Column::TestKey) {
                true => (0..list.lines())
                    .map(|line| match list.value(line, Column::TestKey).filter(|key| !key.is_empty()) {
                        Some(_) => Located::Pending,
                        None => Located::Kept,
                    })
                    .collect(),
                false => Vec::new(),
            };
            let pending = list.lines() + tests.iter().filter(|test| matches!(test, Located::Pending)).count();
            lists.push(Some(Listed { list, origin, located, tests, pending }));
        }
        Ok((lists, refused))
    }
}

fn rekey_shards(mut arguments: Arguments, footprint: &mut Footprint) -> Result<()> {
    let store = arguments.store.open()?;
    // A row in a split left out would seem gone, and its line would be dropped
    for prefix in arguments.prefixes.iter_mut().filter(|_| !arguments.lists.is_empty()) {
        let release = prefix.trim_end_matches('/').split_once('/');
        ensure!(
            release.is_some_and(|(dataset, release)| !dataset.is_empty() && release == NEW_RELEASE),
            "{prefix} is no whole release, as coco-captions/{NEW_RELEASE} is, which lists need"
        );
        *prefix = format!("{}/", prefix.trim_end_matches('/'));
    }
    let (mut pass, mut journal) = RekeyPass::open(&arguments.state, &arguments.lists, &store)?;
    let mut pool = worker_pools_and_footprint::spawn(arguments.threads)?;
    let threads = NonZeroUsize::new(pool.threads_count()).context("the pool has no threads")?;
    // Each worker paces its share of `--rate`; the caller moves alone, between pools, at all of it
    let mut transfers = Transfers::new(&store);
    transfers.pace(arguments.rate, NonZeroUsize::MIN);
    let mut workers = (0..threads.get()).map(|at| RekeyWorker::new(&store, &pass, at)).collect::<Result<Vec<_>>>()?;
    let (mut lists, mut refused_rows) =
        pass.read_lists(&mut transfers, &arguments.lists, arguments.store.bucket.as_deref(), &mut journal)?;
    let mut lines_by_dataset = LinesByDataset::of(&mut lists)?;
    let mut records = RenamedRows::new();
    for path in pass.renamed_files()? {
        open_lines(&path)?;
        read_renamed_rows(&fs::read_to_string(&path)?, &mut records).with_context(|| path.display().to_string())?;
    }
    let (mut names, mut renamed, mut total) = (ShardNames::default(), HashMap::new(), RekeyTotal::default());
    let (mut kept, mut done_datasets) = (HashSet::new(), HashSet::new());
    for prefix in &arguments.prefixes {
        for dataset in pass.list_datasets(&store, prefix)? {
            let (start, mut done) = (Instant::now(), RekeyTotal::default());
            done_datasets.insert(dataset.name.clone());
            let width = match pass.count_workers(&dataset, &store, threads, arguments.memory) {
                Ok(width) => width,
                Err(error) => {
                    dataset.refuse(&[error], &mut done, start.elapsed().as_secs_f64())?;
                    total += done;
                    continue;
                }
            };
            if width.get() != pool.threads_count() {
                pool = worker_pools_and_footprint::spawn(Some(width))?;
            }
            workers.iter_mut().for_each(|worker| worker.transfers.pace(arguments.rate, width));
            let mut parquets: Vec<(u32, &Object)> = Vec::new();
            for object in dataset.shards.iter().flat_map(|shard| &shard.parquets) {
                parquets.push((names.add(&object.key)?, object));
            }
            let places: HashSet<u32> = parquets.iter().map(|&(place, _)| place).collect();
            let rows = lines_by_dataset.named.get(&dataset.name).map_or(&[][..], Vec::as_slice);
            let is_named =
                !rows.is_empty() || !lines_by_dataset.anywhere.is_empty() || !lines_by_dataset.tests.is_empty();
            let is_finished = parquets.iter().all(|(_, object)| pass.is_finished(object, &store));

            // Old keys, checked against `v1`, before any shard of the dataset is replaced or any of
            // its rows is found; a dataset that no line names and that is finished needs none
            let range = fu::ParallelRange::new(0..if is_named || !is_finished { parquets.len() } else { 0 });
            fu::fold_with_scratch(&mut pool, range, fu::DynamicScheduler, &mut workers, |worker, at, _, _| {
                let (place, object) = parquets[at];
                let found = pass.old_keys_of(object, &mut worker.transfers, &mut worker.total);
                // Once checked, keys are kept only to find listed rows by
                let found = found.map(|found| match is_named {
                    true => found,
                    false => OldKeysOf { keys: None, starts: None, ..found },
                });
                worker.old_keys.push((place, found.with_context(|| object.key.clone())));
            })?;
            let (mut old, mut mismatches) = (OldKeys::default(), Vec::new());
            for worker in &mut workers {
                done += std::mem::take(&mut worker.total);
                for (place, found) in worker.old_keys.drain(..) {
                    match found {
                        Ok(OldKeysOf { keys, starts, v1, rows }) => {
                            done.without_v1 += usize::from(matches!(v1, V1::Absent));
                            names.shards[place as usize].rows = rows;
                            let is_unknown = keys.is_none() && matches!(v1, V1::Absent);
                            old.has_unknown |= is_unknown;
                            old.has_keys |= keys.is_some() || is_unknown;
                            // Of a file rekeyed before, only the rows the records name are known
                            let recorded = records.get(names.name(place)).filter(|_| is_unknown).into_iter().flatten();
                            for (&row, record) in recorded {
                                old.by_key.extend(record.old_key.map(|key| (key, place, row)));
                            }
                            for (row, key) in keys.iter().flat_map(|keys| keys.iter().enumerate()) {
                                let Ok(key) = <[u8; 16]>::try_from(key.bytes) else { continue };
                                old.by_key.push((key, place, u32::try_from(row)?));
                            }
                            old.by_shard.extend(keys.map(|keys| (place, keys)));
                            old.starts.extend(starts.map(|starts| (place, starts)));
                        }
                        Err(error) => mismatches.push(error),
                    }
                }
            }
            old.by_key.sort_unstable();
            if !mismatches.is_empty() {
                dataset.refuse(&mismatches, &mut done, start.elapsed().as_secs_f64())?;
                total += done;
                continue;
            }

            // Every listed row and test picture that the dataset may hold, found by the old keys
            let (mut listed_rows, finder) = (ListedRows::new(), Finder { names: &names, old: &old });
            for &(list, line) in rows.iter().chain(&lines_by_dataset.anywhere) {
                let (Some(listed), line) = (&mut lists[list as usize], line as usize) else { continue };
                let found = listed.locate(line, &finder);
                listed.pending -= usize::from(found_again(&mut listed.located[line], found));
                let Located::At(place, row) = listed.located[line] else { continue };
                if places.contains(&place) {
                    let fingerprint = listed.list.value(line, Column::Fingerprint);
                    let fingerprint = fingerprint.and_then(|digits| digits.as_bytes().try_into().ok());
                    listed_rows.entry(place).or_default().push((row, fingerprint));
                }
            }
            for &(list, line) in &lines_by_dataset.tests {
                let (Some(listed), line) = (&mut lists[list as usize], line as usize) else { continue };
                let found = listed.locate_test(line, &finder);
                listed.pending -= usize::from(found_again(&mut listed.tests[line], found));
                let Located::At(place, row) = listed.tests[line] else { continue };
                if places.contains(&place) {
                    listed_rows.entry(place).or_default().push((row, None));
                }
            }
            drop(old);

            let range = fu::ParallelRange::new(0..dataset.shards.len());
            fu::fold_with_scratch(&mut pool, range, fu::DynamicScheduler, &mut workers, |worker, at, _, _| {
                let shard = &dataset.shards[at];
                match pass.rekey(shard, worker, &names, &listed_rows) {
                    Ok((rekeyed, lines)) => {
                        print!("{lines}");
                        worker.total += rekeyed;
                    }
                    Err(error) => {
                        shard.objects().for_each(|object| println!("{}\trefused\t{error:#}", object.key));
                        worker.total.refused += shard.objects().count();
                    }
                }
            })?;
            let mut finished = HashSet::new();
            for worker in &mut workers {
                done += std::mem::take(&mut worker.total);
                finished.extend(worker.rekeyed.drain(..).filter_map(|key| names.get(&key)));
                renamed.extend(worker.renamed.drain(..).map(|(place, row, new)| ((place, row), new)));
                kept.extend(worker.kept.drain(..));
            }
            // Listed rows of shards rekeyed before, named as the store holds them now: a record of
            // an earlier run tells only the fingerprints that a row had, and only where it names
            // the key and fingerprint that the row has
            for (&place, listed) in listed_rows.iter().filter(|(place, _)| finished.contains(*place)) {
                let recorded = records.get(names.name(place));
                let rows = listed.iter().map(|&(row, _)| row).filter(|&row| !renamed.contains_key(&(place, row)));
                let mut rows: Vec<usize> = rows.map(|row| row as usize).collect();
                if rows.is_empty() {
                    continue;
                }
                rows.sort_unstable();
                rows.dedup();
                match pass.names_now(names.name(place), &rows, &mut transfers) {
                    Ok(found) => {
                        for (row, mut new) in found {
                            let row = u32::try_from(row)?;
                            if let Some(saved) = recorded.and_then(|rows| rows.get(&row)).map(|record| record.names)
                                && (saved.key, saved.fingerprint) == (new.key, new.fingerprint)
                            {
                                new.old_fingerprint = saved.old_fingerprint;
                                new.v1_fingerprint = saved.v1_fingerprint.or(new.v1_fingerprint);
                            }
                            renamed.insert((place, row), new);
                        }
                    }
                    Err(error) => {
                        eprintln!("{}: the names of its listed rows are not read: {error:#}", names.name(place))
                    }
                }
            }
            for object in &dataset.others {
                let skip = Skip::of(&object.key, Skip::NoShard);
                println!("{}\tskipped\t{}", object.key, skip.reason());
                done.skip(skip);
            }
            let objects =
                dataset.shards.iter().map(|shard| shard.objects().count()).sum::<usize>() + dataset.others.len();
            if done.objects() != objects {
                eprintln!("{}: the listing counts {} of {objects} objects", dataset.name, done.objects());
            }
            print_dataset(&dataset.name, objects, &done, start.elapsed().as_secs_f64())?;
            total += done;
            let found = RekeyedRows { names: &names, renamed: &renamed, kept: &kept };
            refused_rows +=
                pass.write_lists(&mut lists, &found, ListsToWrite::Complete, &mut transfers, &mut journal)?;

            // Of the datasets done, only what an unwritten list still names is kept
            let located = lists.iter().flatten().flat_map(|listed| listed.located.iter().chain(&listed.tests));
            let places = located.filter_map(|at| if let Located::At(place, _) = at { Some(*place) } else { None });
            let places: HashSet<u32> = places.collect();
            renamed.retain(|(place, _), _| places.contains(place));
            renamed.shrink_to_fit();
            kept.retain(|place| places.contains(place));
            for object in dataset.shards.iter().flat_map(Shard::objects) {
                pass.finished.remove(&object.key);
                records.remove(&object.key);
            }
            let lines = lines_by_dataset.named.get(&dataset.name);
            if lines.is_some_and(|lines| lines.iter().all(|&(list, _)| lists[list as usize].is_none())) {
                lines_by_dataset.named.remove(&dataset.name);
            }
        }
    }

    // Rows of datasets outside the run, which have no keys at all, as text sets, pass as they are
    let mut keyless = HashMap::<String, bool>::new();
    for listed in lists.iter_mut().flatten() {
        for line in 0..listed.located.len() {
            let Located::Pending = listed.located[line] else { continue };
            let Some(dataset) = listed.named_dataset(line).filter(|dataset| !done_datasets.contains(*dataset)) else {
                continue;
            };
            if !keyless.contains_key(dataset) {
                keyless.insert(dataset.into(), !pass.has_keys(dataset, &mut transfers)?);
            }
            if keyless[dataset] {
                listed.located[line] = Located::Kept;
                listed.pending -= 1;
            }
        }
    }
    let found = RekeyedRows { names: &names, renamed: &renamed, kept: &kept };
    refused_rows += pass.write_lists(&mut lists, &found, ListsToWrite::All, &mut transfers, &mut journal)?;
    if total.refused == 0 && refused_rows == 0 && pass.has_lists {
        pass.renamed_files()?.into_iter().try_for_each(fs::remove_file)?;
    }
    footprint.add(&transfers.footprint);
    workers.iter().for_each(|worker| footprint.add(&worker.transfers.footprint));
    ensure!(total.refused + refused_rows == 0, "{} objects and {refused_rows} listed rows were refused", total.refused);
    Ok(())
}

/// The columns that name a listed row and its test picture, in the order of `LIST_COLUMNS`.
#[derive(Clone, Copy)]
enum Column {
    Dataset,
    Shard,
    Row,
    Rows,
    Key,
    Fingerprint,
    TestKey,
}

const LIST_COLUMNS: [&str; 7] = ["dataset", "shard", "row", "rows", "key", "row_sha256", "test_key"];

/// Where a list holds one of the `LIST_COLUMNS`; the translator's tables name the shard in `name`.
fn place_of_column(name: &str, find: impl Fn(&str) -> Option<usize>) -> Option<usize> {
    find(name).or_else(|| if name == "shard" { find("name") } else { None })
}

/// A list as it was read, with the places of the columns that name its rows.
struct List {
    /// Where it came from, which names it in messages and where it is written again.
    path: PathBuf,
    body: Body,
    columns: [Option<usize>; 7],
}

enum Body {
    /// Tab-separated, with a header: the whole text, the span of each record, the header first, and
    /// of each line the spans of the fields that name its row, split once, in the order of
    /// `LIST_COLUMNS` and only for the columns it has.
    Table { text: String, records: Vec<Range<usize>>, spans: Vec<Option<Range<u32>>> },
    /// Parquet: every row, the columns that name them read as text, and the file's own metadata.
    Parquet { batch: RecordBatch, texts: Box<[Option<StringArray>; 7]>, metadata: Vec<KeyValue> },
}

/// Whether a written list gains the columns `shard`, `row` and `key` it lacks, and `row_sha256`
/// where it names rows by shard and row alone, or keeps the columns it has.
#[derive(Clone, Copy)]
enum Columns {
    Gained,
    InPlace,
}

/// A row's new key in both forms, and its new fingerprint.
struct NewKey {
    digest: [u8; 32],
    key: [u8; 64],
    fingerprint: [u8; 16],
}

impl NewKey {
    fn new(digest: [u8; 32], fingerprint: [u8; 16]) -> Self {
        let mut key = [0; 64];
        parquet_and_tar_shards::write_hex(&digest, &mut key);
        Self { digest, key, fingerprint }
    }
}

/// A row's place in `v4`: its shard, its row, and how many rows the shard holds.
#[derive(Clone, Copy)]
struct Place<'shard> {
    shard: &'shard str,
    row: u64,
    rows: u64,
}

/// What a listed line becomes. A part that is `None` stays as it is: the key and fingerprint of a
/// row whose shard keeps its keys, the place of a row whose dataset has no keys, and the test key
/// of a test picture whose shard keeps its keys.
struct Replacement<'shard> {
    new: Option<NewKey>,
    place: Option<Place<'shard>>,
    test: Option<NewKey>,
}

/// What becomes of a listed line: renamed whole, left out since its row is gone, or refused.
// Each is decided and read for one line and never kept, so boxing the large one buys nothing.
#[allow(clippy::large_enum_variant)]
enum Decision<'shard> {
    Replace(Replacement<'shard>),
    Drop,
    Refuse(String),
}

/// A list written again, with how many rows it kept as they were and left out, or the reasons it
/// is not, a line for each refused row.
enum Rendered {
    Written { bytes: Vec<u8>, kept: usize, kept_tests: usize, dropped: usize },
    Refused { count: usize, reasons: String },
}

/// The records of a tab-separated text without their line breaks; a quoted field may hold one.
fn split_records(text: &str, records: &mut Vec<Range<usize>>) {
    let (mut start, mut is_quoted) = (0, false);
    for (at, byte) in text.bytes().enumerate() {
        match byte {
            b'"' => is_quoted = !is_quoted,
            b'\n' if !is_quoted => {
                let end = if text.as_bytes()[..at].ends_with(b"\r") { at - 1 } else { at };
                records.push(start..end);
                start = at + 1;
            }
            _ => {}
        }
    }
    if start < text.len() {
        records.push(start..text.len());
    }
}

/// The spans of a record's fields; a quoted field may hold a tab.
fn fields(text: &str, record: Range<usize>) -> impl Iterator<Item = Range<usize>> + '_ {
    let (mut start, mut is_quoted) = (Some(record.start), false);
    std::iter::from_fn(move || {
        let from = start?;
        for at in from..record.end {
            match text.as_bytes()[at] {
                b'"' => is_quoted = !is_quoted,
                b'\t' if !is_quoted => {
                    start = Some(at + 1);
                    return Some(from..at);
                }
                _ => {}
            }
        }
        start = None;
        Some(from..record.end)
    })
}

/// Where a list is written under a folder: at its own path from the root.
fn relative(path: &Path) -> Result<PathBuf> {
    let mut relative = PathBuf::new();
    for component in path.components() {
        match component {
            Component::Normal(part) => relative.push(part),
            Component::ParentDir => bail!("{} climbs out of its folder", path.display()),
            Component::RootDir | Component::CurDir | Component::Prefix(_) => {}
        }
    }
    Ok(relative)
}

/// Digits of the row and of the rows of a place, kept between lines.
#[derive(Default)]
struct Digits {
    row: String,
    rows: String,
}

impl Digits {
    fn of(&mut self, place: Option<Place>) -> Result<&Self> {
        self.row.clear();
        self.rows.clear();
        if let Some(place) = place {
            write!(self.row, "{}", place.row)?;
            write!(self.rows, "{}", place.rows)?;
        }
        Ok(self)
    }
}

impl Replacement<'_> {
    fn value<'this>(&'this self, column: Column, digits: &'this Digits) -> Option<&'this str> {
        let text = |digits: &'this [u8]| std::str::from_utf8(digits).ok();
        match column {
            Column::Key => self.new.as_ref().and_then(|new| text(&new.key)),
            Column::Fingerprint => self.new.as_ref().and_then(|new| text(&new.fingerprint)),
            Column::Shard => self.place.map(|place| place.shard),
            Column::Row => self.place.map(|_| digits.row.as_str()),
            Column::Rows => self.place.map(|_| digits.rows.as_str()),
            Column::TestKey => self.test.as_ref().and_then(|test| text(&test.key)),
            Column::Dataset => None,
        }
    }

    fn digest(&self, column: Column) -> Option<[u8; 32]> {
        match column {
            Column::Key => self.new.as_ref().map(|new| new.digest),
            Column::TestKey => self.test.as_ref().map(|test| test.digest),
            _ => None,
        }
    }
}

impl List {
    /// Reads a list from its bytes: Parquet or tab-separated, as its name says, and nothing else.
    fn parse(path: &Path, bytes: Bytes) -> Result<Self> {
        let mut columns = [None; 7];
        let body = match path.extension().and_then(|extension| extension.to_str()) {
            Some("parquet") => {
                let reader = ParquetRecordBatchReaderBuilder::try_new(bytes)?;
                let pairs = reader.metadata().file_metadata().key_value_metadata().into_iter().flatten();
                let metadata = pairs.filter(|pair| pair.key != ARROW_SCHEMA_META_KEY).cloned().collect();
                let schema = reader.schema().clone();
                let batches = reader.build()?.collect::<Result<Vec<_>, _>>()?;
                let batch = concat_batches(&schema, &batches)?;
                let mut texts: [Option<StringArray>; 7] = Default::default();
                for ((place, text), name) in columns.iter_mut().zip(&mut texts).zip(LIST_COLUMNS) {
                    if let Some(at) = place_of_column(name, |name| schema.index_of(name).ok()) {
                        *place = Some(at);
                        let column = batch.column(at);
                        *text = Some(match column.data_type() {
                            DataType::FixedSizeBinary(_) => bail!("its column {name} holds new keys already"),
                            _ => cast(column, &DataType::Utf8)?.as_string::<i32>().clone(),
                        });
                    }
                }
                Body::Parquet { batch, texts: Box::new(texts), metadata }
            }
            Some("tsv") => {
                let text = String::from_utf8(bytes.to_vec())?;
                let mut records = Vec::new();
                split_records(&text, &mut records);
                let header = records.first().with_context(|| format!("{} has no header", path.display()))?;
                for (place, name) in columns.iter_mut().zip(LIST_COLUMNS) {
                    *place = place_of_column(name, |name| {
                        fields(&text, header.clone()).position(|span| text[span] == *name)
                    });
                }
                let places: Vec<usize> = columns.iter().flatten().copied().collect();
                let mut spans = Vec::with_capacity(records.len().saturating_sub(1) * places.len());
                for record in &records[1..] {
                    let mut found: [Option<Range<u32>>; LIST_COLUMNS.len()] = Default::default();
                    for (place, span) in fields(&text, record.clone()).enumerate() {
                        if let Some(at) = places.iter().position(|&wanted| wanted == place) {
                            found[at] = Some(u32::try_from(span.start)?..u32::try_from(span.end)?);
                        }
                    }
                    spans.extend(found.into_iter().take(places.len()));
                }
                Body::Table { text, records, spans }
            }
            _ => bail!("{} is neither tab-separated nor Parquet", path.display()),
        };
        Ok(Self { path: path.into(), body, columns })
    }

    fn lines(&self) -> usize {
        match &self.body {
            Body::Table { records, .. } => records.len() - 1,
            Body::Parquet { batch, .. } => batch.num_rows(),
        }
    }

    fn has(&self, column: Column) -> bool {
        self.columns[column as usize].is_some()
    }

    /// Where the field of a tab-separated line stands in the text, if the line has it.
    fn span(&self, line: usize, column: Column) -> Option<Range<usize>> {
        let Body::Table { spans, .. } = &self.body else { return None };
        self.columns[column as usize]?;
        let (count, at) =
            (self.columns.iter().flatten().count(), self.columns[..column as usize].iter().flatten().count());
        spans[line * count + at].clone().map(|span| span.start as usize..span.end as usize)
    }

    fn value(&self, line: usize, column: Column) -> Option<&str> {
        match &self.body {
            Body::Table { text, .. } => self.span(line, column).map(|span| &text[span]),
            Body::Parquet { texts, .. } => {
                let texts = texts[column as usize].as_ref()?;
                texts.is_valid(line).then(|| texts.value(line))
            }
        }
    }

    /// The list with each line as `decide` says, unless it refuses one.
    fn render<'shard>(&self, decide: impl Fn(usize) -> Decision<'shard>, columns: Columns) -> Result<Rendered> {
        let (mut count, mut kept, mut kept_tests, mut dropped, mut reasons) = (0, 0, 0, 0, String::new());
        for line in 0..self.lines() {
            match decide(line) {
                Decision::Refuse(why) => {
                    count += 1;
                    writeln!(reasons, "{line}\t{why}")?;
                }
                Decision::Drop => dropped += 1,
                Decision::Replace(replacement) => {
                    kept += usize::from(replacement.new.is_none());
                    let has_test = self.value(line, Column::TestKey).is_some_and(|key| !key.is_empty());
                    kept_tests += usize::from(has_test && replacement.test.is_none());
                }
            }
        }
        if count > 0 {
            return Ok(Rendered::Refused { count, reasons });
        }
        let bytes = match &self.body {
            Body::Table { text, records, .. } => self.render_table(text, records, &decide, columns)?,
            Body::Parquet { batch, texts, metadata } => {
                self.render_parquet(batch, texts, metadata, &decide, columns)?
            }
        };
        Ok(Rendered::Written { bytes, kept, kept_tests, dropped })
    }

    fn gained(&self, columns: Columns) -> [bool; 4] {
        let is_placed_alone = self.has(Column::Shard) && self.has(Column::Row) && !self.has(Column::Key);
        match columns {
            Columns::Gained => [
                !self.has(Column::Shard),
                !self.has(Column::Row),
                !self.has(Column::Key),
                is_placed_alone && !self.has(Column::Fingerprint),
            ],
            Columns::InPlace => [false; 4],
        }
    }

    /// The columns a line's replacement writes over.
    const REPLACED: [Column; 6] =
        [Column::Key, Column::Fingerprint, Column::Shard, Column::Row, Column::Rows, Column::TestKey];

    /// Refuses a list written again in place unless, read back, each line that stays holds the new
    /// keys and fingerprint `decide` gives it and its old value in every other column.
    fn prove<'shard>(&self, bytes: &Bytes, decide: impl Fn(usize) -> Decision<'shard>) -> Result<()> {
        let replaced =
            |place: usize| Self::REPLACED.into_iter().find(|&column| self.columns[column as usize] == Some(place));
        let mut kept = Vec::with_capacity(self.lines());
        for line in 0..self.lines() {
            match decide(line) {
                Decision::Replace(replacement) => kept.push((line, replacement)),
                Decision::Drop => {}
                Decision::Refuse(why) => bail!("line {line} is refused: {why}"),
            }
        }
        let mut digits = Digits::default();
        match &self.body {
            Body::Table { text, records, .. } => {
                let (new, mut lines) = (std::str::from_utf8(bytes)?, Vec::new());
                split_records(new, &mut lines);
                ensure!(lines.len() == kept.len() + 1, "it has {} lines, not {}", lines.len(), kept.len() + 1);
                ensure!(new[lines[0].clone()] == text[records[0].clone()], "its header changed");
                for ((line, replacement), new_line) in kept.iter().zip(&lines[1..]) {
                    let digits = digits.of(replacement.place)?;
                    let mut found = fields(new, new_line.clone()).map(|span| &new[span]);
                    for (place, span) in fields(text, records[line + 1].clone()).enumerate() {
                        let value = replaced(place).and_then(|column| replacement.value(column, digits));
                        ensure!(found.next() == Some(value.unwrap_or(&text[span])), "line {line} reads differently");
                    }
                    ensure!(found.next().is_none(), "line {line} has more fields");
                }
            }
            Body::Parquet { batch, texts, .. } => {
                let reader = ParquetRecordBatchReaderBuilder::try_new(bytes.clone())?;
                let schema = reader.schema().clone();
                let new = concat_batches(&schema, &reader.build()?.collect::<Result<Vec<_>, _>>()?)?;
                ensure!(new.num_rows() == kept.len(), "it has {} rows, not {}", new.num_rows(), kept.len());
                let names = |batch: &RecordBatch| {
                    batch.schema().fields().iter().map(|field| field.name().clone()).collect::<Vec<_>>()
                };
                ensure!(names(&new) == names(batch), "its columns changed");
                let lines = UInt64Array::from_iter_values(kept.iter().map(|&(line, _)| line as u64));
                for (place, (old, new)) in batch.columns().iter().zip(new.columns()).enumerate() {
                    let is_same = match replaced(place) {
                        None => take(old, &lines, None)?.as_ref() == new.as_ref(),
                        Some(column @ (Column::Key | Column::TestKey)) => {
                            let new = new.as_fixed_size_binary_opt().context("its keys are not 32 bytes")?;
                            let mut digests = kept.iter().map(|(_, replacement)| replacement.digest(column));
                            new.iter().all(|found| digests.next().flatten().as_ref().map(|digest| &digest[..]) == found)
                        }
                        Some(column) => {
                            let (old, new) = (texts[column as usize].as_ref(), cast(new, &DataType::Utf8)?);
                            let new = new.as_string::<i32>();
                            kept.iter().enumerate().try_fold(true, |is_same, (at, (line, replacement))| {
                                let old = old.filter(|old| old.is_valid(*line)).map(|old| old.value(*line));
                                let value = replacement.value(column, digits.of(replacement.place)?).or(old);
                                anyhow::Ok(is_same && value == new.is_valid(at).then(|| new.value(at)))
                            })?
                        }
                    };
                    ensure!(is_same, "its column {} reads differently", schema.field(place).name());
                }
            }
        }
        Ok(())
    }

    /// The text with the parts of each line that change written over, the lines whose rows are
    /// gone left out, the columns gained added, and every other byte as it was.
    fn render_table<'shard>(
        &self,
        text: &str,
        records: &[Range<usize>],
        decide: &impl Fn(usize) -> Decision<'shard>,
        columns: Columns,
    ) -> Result<Vec<u8>> {
        let gained = self.gained(columns);
        let gainable = [Column::Shard, Column::Row, Column::Key, Column::Fingerprint];
        let mut out = String::with_capacity(text.len());
        out.push_str(&text[..records[0].end]);
        for (_, column) in gained.iter().zip(gainable).filter(|(gains, _)| **gains) {
            out.push('\t');
            out.push_str(LIST_COLUMNS[column as usize]);
        }
        let (mut cursor, mut digits) = (records[0].end, Digits::default());
        for (line, record) in records[1..].iter().enumerate() {
            let replacement = match decide(line) {
                Decision::Replace(replacement) => replacement,
                Decision::Drop => {
                    // The break before it goes with it, and the one after it ends the line before
                    cursor = record.end;
                    continue;
                }
                Decision::Refuse(_) => continue,
            };
            let digits = digits.of(replacement.place)?;
            let mut edits: [Option<(Range<usize>, &str)>; 6] = Default::default();
            for (edit, column) in edits.iter_mut().zip(Self::REPLACED) {
                let span = self.span(line, column);
                *edit = span.zip(replacement.value(column, digits));
            }
            edits.sort_by_key(|edit| edit.as_ref().map(|(span, _)| span.start));
            for (span, value) in edits.into_iter().flatten() {
                out.push_str(&text[cursor..span.start]);
                out.push_str(value);
                cursor = span.end;
            }
            out.push_str(&text[cursor..record.end]);
            cursor = record.end;
            for (_, column) in gained.iter().zip(gainable).filter(|(gains, _)| **gains) {
                out.push('\t');
                out.push_str(replacement.value(column, digits).unwrap_or_default());
            }
        }
        out.push_str(&text[cursor..]);
        Ok(out.into_bytes())
    }

    /// The rows with the columns that change written over, keys as the 32 bytes the shards hold,
    /// the rows that are gone left out, the columns gained added, and the file's metadata kept.
    fn render_parquet<'shard>(
        &self,
        batch: &RecordBatch,
        texts: &[Option<StringArray>; 7],
        metadata: &[KeyValue],
        decide: &impl Fn(usize) -> Decision<'shard>,
        columns: Columns,
    ) -> Result<Vec<u8>> {
        let (mut arrays, mut fields) = (batch.columns().to_vec(), batch.schema().fields().to_vec());
        let mut digits = Digits::default();
        let digests = |column: Column| -> Result<ArrayRef> {
            let mut digests = FixedSizeBinaryBuilder::with_capacity(batch.num_rows(), 32);
            for line in 0..batch.num_rows() {
                match decide(line) {
                    Decision::Replace(replacement) => match replacement.digest(column) {
                        Some(digest) => digests.append_value(digest)?,
                        None if self.value(line, column).is_none_or(str::is_empty) => digests.append_null(),
                        None => bail!("row {line} keeps a key that is not the 32 bytes of the shards"),
                    },
                    _ => digests.append_null(),
                }
            }
            Ok(Arc::new(digests.finish()))
        };
        for column in Self::REPLACED {
            let (Some(place), Some(old)) = (self.columns[column as usize], texts[column as usize].as_ref()) else {
                continue;
            };
            if let Column::Key | Column::TestKey = column {
                arrays[place] = digests(column)?;
                let field = Field::new(LIST_COLUMNS[column as usize], DataType::FixedSizeBinary(32), true);
                fields[place] = Arc::new(field.with_metadata(fields[place].metadata().clone()));
                continue;
            }
            let mut new = StringBuilder::with_capacity(old.len(), old.value_data().len());
            for line in 0..old.len() {
                let decision = decide(line);
                let value = match &decision {
                    Decision::Replace(replacement) => replacement.value(column, digits.of(replacement.place)?),
                    Decision::Drop | Decision::Refuse(_) => None,
                };
                new.append_option(value.or_else(|| old.is_valid(line).then(|| old.value(line))));
            }
            arrays[place] = cast(&new.finish(), batch.schema().field(place).data_type())?;
        }
        let [gains_shard, gains_row, gains_key, gains_fingerprint] = self.gained(columns);
        let (mut shards, mut rows, mut fingerprints) =
            (StringBuilder::new(), UInt64Builder::new(), StringBuilder::new());
        let mut kept = Vec::with_capacity(batch.num_rows());
        for line in 0..batch.num_rows() {
            let decision = decide(line);
            let (place, fingerprint) = match &decision {
                Decision::Replace(replacement) => (replacement.place, replacement.value(Column::Fingerprint, &digits)),
                _ => (None, None),
            };
            shards.append_option(place.map(|place| place.shard));
            rows.append_option(place.map(|place| place.row));
            fingerprints.append_option(fingerprint);
            kept.push(!matches!(decision, Decision::Drop));
        }
        let gained = [
            (gains_shard, "shard", DataType::Utf8, Arc::new(shards.finish()) as ArrayRef),
            (gains_row, "row", DataType::UInt64, Arc::new(rows.finish())),
            (
                gains_key,
                "key",
                DataType::FixedSizeBinary(32),
                if gains_key { digests(Column::Key)? } else { Arc::new(StringArray::from(Vec::<&str>::new())) },
            ),
            (gains_fingerprint, "row_sha256", DataType::Utf8, Arc::new(fingerprints.finish())),
        ];
        for (_, name, kind, array) in gained.into_iter().filter(|(gains, ..)| *gains) {
            arrays.push(array);
            fields.push(Arc::new(Field::new(name, kind, true)));
        }
        let schema = Arc::new(Schema::new_with_metadata(fields, batch.schema().metadata().clone()));
        let batch = filter_record_batch(&RecordBatch::try_new(schema, arrays)?, &BooleanArray::from(kept))?;
        let properties = parquet_and_tar_shards::properties(1 << 20)?;
        let properties = WriterProperties::into_builder(properties).set_key_value_metadata(Some(metadata.to_vec()));
        let mut bytes = Vec::new();
        let mut writer = ArrowWriter::try_new(&mut bytes, batch.schema(), Some(properties.build()))?;
        writer.write(&batch)?;
        writer.close()?;
        Ok(bytes)
    }
}

fn dataset_of(key: &str) -> &str {
    key.split('/').next().unwrap_or(key)
}

fn key_type() -> DataType {
    DataType::FixedSizeBinary(32)
}

/// A shard's schemas once `key` holds 32 bytes, and the one leaf of `key`.
struct KeyTarget {
    arrow: SchemaRef,
    parquet: SchemaDescriptor,
    root: usize,
    leaf: usize,
}

fn key_target(old: &ArrowReaderMetadata) -> Result<KeyTarget> {
    let schema = old.schema();
    let (root, field) = schema.column_with_name(KEY).context("it has no key")?;
    let old_parquet = old.parquet_schema();
    let mut leaves = (0..old_parquet.num_columns()).filter(|&at| old_parquet.get_column_root_idx(at) == root);
    let (Some(leaf), None) = (leaves.next(), leaves.next()) else { bail!("its key is nested") };

    let new_field = Field::new(KEY, key_type(), false).with_metadata(field.metadata().clone());
    let mut fields = schema.fields().to_vec();
    fields[root] = Arc::new(new_field.clone());
    let mut metadata = schema.metadata().clone();
    metadata.remove(LISTED_COLUMNS);
    let arrow = Arc::new(Schema::new_with_metadata(fields, metadata));

    let converted = ArrowSchemaConverter::new().convert(&Schema::new(vec![new_field]))?;
    let old_root = old_parquet.root_schema();
    let mut roots = old_root.get_fields().to_vec();
    roots[root] = converted.root_schema().get_fields()[0].clone();
    let parquet =
        SchemaDescriptor::new(Arc::new(Type::group_type_builder(old_root.name()).with_fields(roots).build()?));
    Ok(KeyTarget { arrow, parquet, root, leaf })
}

/// Hashes hold nothing to look up, so a dictionary or bounds would only add to them.
fn key_properties(old: &ArrowReaderMetadata) -> Result<WriterProperties> {
    let pairs = old.metadata().file_metadata().key_value_metadata().into_iter().flatten();
    let pairs = pairs.filter(|pair| pair.key != ARROW_SCHEMA_META_KEY && pair.key != LISTED_COLUMNS);
    Ok(WriterProperties::builder()
        .set_key_value_metadata(Some(pairs.cloned().collect()))
        .set_compression(Compression::ZSTD(ZstdLevel::try_new(3)?))
        .set_dictionary_enabled(false)
        .set_statistics_enabled(EnabledStatistics::None)
        .set_offset_index_disabled(true)
        .set_max_row_group_row_count(None)
        .build())
}

/// The new file: each old row group with its old chunks, but for `key`, which holds `keys`.
fn rewrite_keys(old: &Bytes, footer: &ArrowReaderMetadata, target: &KeyTarget, keys: &[[u8; 32]]) -> Result<Bytes> {
    let metadata = footer.metadata();
    let rows = usize::try_from(metadata.file_metadata().num_rows())?;
    ensure!(keys.len() == rows, "{} keys for {rows} rows", keys.len());
    let options = ArrowWriterOptions::new()
        .with_properties(key_properties(footer)?)
        .with_parquet_schema(target.parquet.clone())
        .with_schema_root(target.parquet.root_schema().name().into());
    let mut new = Vec::with_capacity(old.len());
    let writer = ArrowWriter::try_new_with_options(&mut new, target.arrow.clone(), options)?;
    let (mut file, writers) = writer.into_serialized_writer()?;
    let field = target.arrow.field(target.root);
    let mut start = 0;
    for (group, old_group) in metadata.row_groups().iter().enumerate() {
        let rows = usize::try_from(old_group.num_rows())?;
        let mut leaves = writers.create_column_writers(group)?.into_iter();
        let mut out = file.next_row_group()?;
        for (at, chunk) in old_group.columns().iter().enumerate() {
            let mut writer = leaves.next().context("a column has no writer")?;
            if at != target.leaf {
                let close = ColumnCloseResult {
                    bytes_written: u64::try_from(chunk.compressed_size())?,
                    rows_written: rows as u64,
                    metadata: chunk.clone(),
                    bloom_filter: None,
                    column_index: None,
                    offset_index: None,
                };
                out.append_column(old, close)?;
                continue;
            }
            let values = Buffer::from_slice_ref(keys[start..start + rows].as_flattened());
            let column: ArrayRef = Arc::new(FixedSizeBinaryArray::try_new(32, values, None)?);
            for leaf in compute_leaves(field, &column)? {
                writer.write(&leaf)?;
            }
            writer.close()?.append_to_row_group(&mut out)?;
        }
        out.close()?;
        start += rows;
    }
    file.finish()?;
    drop(file);
    Ok(new.into())
}

/// Refuses the new file unless it holds the old row groups, the old bytes of every chunk but the
/// key's, and the keys.
fn prove_keys(
    old: &Bytes,
    footer: &ArrowReaderMetadata,
    target: &KeyTarget,
    new: &Bytes,
    keys: &[[u8; 32]],
) -> Result<()> {
    let reader = ParquetRecordBatchReaderBuilder::try_new(new.clone())?;
    let (old_groups, new_groups) = (footer.metadata().row_groups(), reader.metadata().row_groups());
    ensure!(old_groups.len() == new_groups.len(), "it has {} row groups, not {}", new_groups.len(), old_groups.len());
    for (group, (old_group, new_group)) in old_groups.iter().zip(new_groups).enumerate() {
        ensure!(old_group.num_rows() == new_group.num_rows(), "row group {group} has another number of rows");
        let chunks = old_group.columns().iter().zip(new_group.columns()).enumerate();
        for (_, (old_chunk, new_chunk)) in chunks.filter(|(at, _)| *at != target.leaf) {
            let bytes = |file: &Bytes, (start, length): (u64, u64)| -> Result<Bytes> {
                Ok(file.slice(usize::try_from(start)?..usize::try_from(start + length)?))
            };
            let same = bytes(old, old_chunk.byte_range())? == bytes(new, new_chunk.byte_range())?
                && old_chunk.num_values() == new_chunk.num_values();
            ensure!(same, "the chunk of {} in row group {group} changed", old_chunk.column_path());
        }
    }
    ensure!(reader.schema().field(target.root).data_type() == &key_type(), "its key does not read as 32 bytes");
    let mask = ProjectionMask::leaves(reader.parquet_schema(), [target.leaf]);
    let mut start = 0;
    for batch in reader.with_projection(mask).build()? {
        let batch = batch?;
        let read = batch.column(0).as_fixed_size_binary();
        let expected = keys.get(start..start + read.len()).context("it has more rows than keys")?;
        ensure!(read.null_count() == 0 && read.value_data() == expected.as_flattened(), "its keys read differently");
        start += read.len();
    }
    ensure!(start == keys.len(), "{start} keys read back, not {}", keys.len());
    Ok(())
}

/// A member of an archive held in memory: where its header starts, and how many bytes follow it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Member {
    header: usize,
    length: usize,
}

impl Member {
    /// Where its bytes start, as `tar_byte_offset` says.
    fn offset(&self) -> usize {
        self.header + TAR_BLOCK
    }

    fn bytes<'tar>(&self, tar: &'tar [u8]) -> &'tar [u8] {
        &tar[self.offset()..][..self.length]
    }
}

/// A header field of octal digits, ended by a zero byte or a space.
fn octal(field: &[u8]) -> Result<u64> {
    let digits = field.split(|&byte| byte == 0 || byte == b' ').find(|part| !part.is_empty());
    let digits = digits.with_context(|| format!("a field {field:?} has no digits"))?;
    // The parser would take a sign
    ensure!(digits.iter().all(|digit| (b'0'..=b'7').contains(digit)), "a field {field:?} is not octal");
    Ok(u64::from_str_radix(std::str::from_utf8(digits)?, 8)?)
}

/// Refuses a header that is not one plain file's, named in its own 100 bytes, under a checksum
/// that holds.
fn check_header(header: &[u8; TAR_BLOCK]) -> Result<()> {
    match header[156] {
        b'0' | 0 => {}
        b'L' | b'K' => bail!("it is a GNU long name"),
        b'x' | b'g' => bail!("it is a pax header"),
        kind => bail!("it is of type {:?}, not a file", char::from(kind)),
    }
    match &header[257..265] {
        b"ustar\x0000" => ensure!(header[345..500].iter().all(|&byte| byte == 0), "its name goes on in the prefix"),
        // The old GNU header has no prefix there, and names the file in the same 100 bytes.
        b"ustar  \0" => {}
        _ => bail!("its header is neither ustar nor GNU"),
    }
    // The checksum is summed with its own field read as spaces.
    let summed =
        header.iter().enumerate().map(|(at, &byte)| if (148..156).contains(&at) { 32 } else { u64::from(byte) });
    ensure!(octal(&header[148..156])? == summed.sum::<u64>(), "its checksum does not hold");
    Ok(())
}

/// The extension of the old name, after its last dot.
fn extension_of(header: &[u8]) -> Result<&[u8]> {
    let name = &header[..100];
    let name = &name[..name.iter().position(|&byte| byte == 0).unwrap_or(name.len())];
    let dot = name.iter().rposition(|&byte| byte == b'.');
    let extension = &name[dot.with_context(|| format!("the name {:?} has no extension", name.escape_ascii()))? + 1..];
    let is_short = !extension.is_empty() && extension.len() <= EXTENSION && !extension.contains(&b'/');
    ensure!(is_short, "the name {} has no short extension", name.escape_ascii());
    Ok(extension)
}

/// The members of the archive in order, which their headers and padded bytes tile up to the zero
/// blocks at its end.
fn walk(tar: &[u8], members: &mut Vec<Member>) -> Result<()> {
    members.clear();
    let mut at = 0;
    while at + TAR_BLOCK <= tar.len() {
        let header: &[u8; TAR_BLOCK] = tar[at..at + TAR_BLOCK].try_into()?;
        if header.iter().all(|&byte| byte == 0) {
            ensure!(tar[at..].iter().all(|&byte| byte == 0), "bytes follow the end of the archive at {at}");
            return Ok(());
        }
        check_header(header).with_context(|| format!("the member at {at}"))?;
        let length = usize::try_from(octal(&header[124..136])?)?;
        members.push(Member { header: at, length });
        let padded = length.checked_next_multiple_of(TAR_BLOCK).context("a member is too long")?;
        at = at.checked_add(TAR_BLOCK).and_then(|at| at.checked_add(padded)).context("a member is too long")?;
    }
    bail!("the archive ends inside a member, or without its end")
}

/// The archive with each member named by its key: the old bytes but for the names and checksums.
fn rename_members(old: &[u8], members: &[Member], keys: &[[u8; 32]]) -> Result<Vec<u8>> {
    let mut new = old.to_vec();
    for (member, key) in members.iter().zip(keys) {
        let at = member.header..member.offset();
        let extension = extension_of(&old[at.clone()])?;
        parquet_and_tar_shards::write_name((&mut new[at]).try_into()?, key, extension)?;
    }
    Ok(new)
}

/// Refuses the renamed archive unless another parser finds every member where the walk did, under
/// its new name and with the bytes its key names, and every byte outside the headers is as it was.
fn prove_archive(
    old: &[u8],
    new: &[u8],
    members: &[Member],
    keys: &[[u8; 32]],
    hashed: &mut Vec<[u8; 32]>,
) -> Result<()> {
    ensure!(new.len() == old.len(), "it is {} bytes, not {}", new.len(), old.len());
    let mut archive = tar::Archive::new(Cursor::new(new));
    let mut entries = archive.entries_with_seek()?;
    let mut digits = [0u8; 64];
    for (at, (member, key)) in members.iter().zip(keys).enumerate() {
        let entry = entries.next().with_context(|| format!("the parser finds {at} members of {}", members.len()))??;
        let header = usize::try_from(entry.raw_header_position())?;
        let found = Member { header, length: usize::try_from(entry.size())? };
        ensure!(
            found == *member && usize::try_from(entry.raw_file_position()) == Ok(member.offset()),
            "member {at} is {found:?} to the parser"
        );
        parquet_and_tar_shards::write_hex(key, &mut digits);
        let path = entry.path_bytes();
        ensure!(
            path.starts_with(&digits) && path.get(64) == Some(&b'.'),
            "member {at} is named {}",
            path.escape_ascii()
        );
    }
    ensure!(entries.next().is_none(), "the parser finds more than {} members", members.len());
    hashed.clear();
    row_keys_and_fingerprints::sha256_many(
        &members.iter().map(|member| member.bytes(new)).collect::<Vec<_>>(),
        hashed,
    )?;
    let wrong = hashed.iter().zip(keys).position(|(hashed, key)| hashed != key);
    ensure!(wrong.is_none(), "member {} does not hold the bytes of its key", wrong.unwrap_or_default());
    let outside = |tar: &[u8]| {
        let mut hasher = sz::Hasher::new(0);
        let mut start = 0;
        for member in members {
            hasher.update(&tar[start..member.header]);
            start = member.offset();
        }
        hasher.update(&tar[start..]).digest()
    };
    ensure!(outside(old) == outside(new), "bytes outside the headers changed");
    Ok(())
}

#[cfg(test)]
mod tests {
    use arrow::array::{BinaryArray, Float64Array, Int64Array};
    use corpus_tools::library::bucket_or_folder_store;
    use corpus_tools::library::row_keys_and_fingerprints::fingerprint_rows;

    use super::*;

    const SHARD: &str = "set/v4/train/all-00000.parquet";
    const OTHER: &str = "other/v4/train/all-00000.parquet";
    const PICTURES: [&[u8]; 3] = [&[1; 700], b"abc", &[2; 1500]];

    fn texts(texts: &[&str]) -> ArrayRef {
        Arc::new(StringArray::from(texts.to_vec()))
    }

    fn uuid_column(count: u8) -> ArrayRef {
        Arc::new(FixedSizeBinaryArray::try_from_iter((0..count).map(|at| [at; 16])).unwrap())
    }

    /// A Parquet file of one row group, written with the defaults, which give it a page index.
    fn write_parquet(path: &Path, batch: &RecordBatch, properties: Option<WriterProperties>) {
        fs::create_dir_all(path.parent().unwrap()).unwrap();
        let mut writer = ArrowWriter::try_new(File::create(path).unwrap(), batch.schema(), properties).unwrap();
        writer.write(batch).unwrap();
        writer.close().unwrap();
    }

    /// A Parquet file of row groups of two rows, and of one at the end.
    fn write_in_pairs(path: &Path, batch: &RecordBatch) {
        fs::create_dir_all(path.parent().unwrap()).unwrap();
        let mut writer = ArrowWriter::try_new(File::create(path).unwrap(), batch.schema(), None).unwrap();
        for start in (0..batch.num_rows()).step_by(2) {
            writer.write(&batch.slice(start, 2.min(batch.num_rows() - start))).unwrap();
            writer.flush().unwrap();
        }
        writer.close().unwrap();
    }

    fn read(path: &Path) -> RecordBatch {
        let shard = bucket_or_folder_store::map(path).unwrap();
        let builder = ParquetRecordBatchReaderBuilder::try_new(shard).unwrap();
        let schema = builder.schema().clone();
        let batches: Vec<_> = builder.build().unwrap().map(Result::unwrap).collect();
        concat_batches(&schema, &batches).unwrap()
    }

    /// A shard of three pictures in two row groups, whose keys name its members as `pictures`
    /// named them before; the first and the last were one original stored twice.
    fn write_packed_shard(root: &Path, shard: &str, first_key: u64, naming: Naming) -> Vec<String> {
        let path = root.join(shard);
        fs::create_dir_all(path.parent().unwrap()).unwrap();
        let keys: Vec<String> = (0..PICTURES.len() as u64).map(|at| format!("{:016x}", first_key + at % 2)).collect();
        let mut builder = tar::Builder::new(Vec::new());
        let mut offsets = Vec::new();
        for (key, bytes) in keys.iter().zip(PICTURES) {
            let mut header = tar::Header::new_ustar();
            header.set_size(bytes.len() as u64);
            header.set_mode(0o644);
            builder.append_data(&mut header, format!("{key}.jpg"), bytes).unwrap();
            offsets.push(i64::try_from(builder.get_ref().len() - bytes.len().next_multiple_of(512)).unwrap());
        }
        fs::write(path.with_extension("tar"), builder.into_inner().unwrap()).unwrap();
        let mut columns = vec![
            ("key", Arc::new(StringArray::from_iter_values(&keys)) as ArrayRef),
            (OFFSET, Arc::new(Int64Array::from(offsets))),
            (LENGTH, Arc::new(Int64Array::from_iter_values(PICTURES.map(|bytes| i64::try_from(bytes.len()).unwrap())))),
            ("caption", texts(&["one", "two", "three"])),
        ];
        if let Naming::Named = naming {
            columns.extend([("item", uuid_column(3)), ("source", uuid_column(3))]);
        }
        write_in_pairs(&path, &RecordBatch::try_from_iter(columns).unwrap());
        keys
    }

    /// `v1` beside `v4`, holding the same rows, with the old key of one row as given.
    fn write_v1(root: &Path, shard: &str, row: usize, key: &str) {
        write_v1_with(root, shard, row, key, None);
    }

    /// The same, with the caption of that row as given, so its fingerprint differs from `v4`'s.
    fn write_v1_with(root: &Path, shard: &str, row: usize, key: &str, caption: Option<&str>) {
        let batch = read(&root.join(shard));
        let schema = batch.schema();
        let mut keys: Vec<String> = batch[KEY].as_string::<i32>().iter().map(|key| key.unwrap().to_string()).collect();
        keys[row] = key.into();
        let mut columns = batch.columns().to_vec();
        columns[schema.index_of(KEY).unwrap()] = Arc::new(StringArray::from(keys));
        if let Some(caption) = caption {
            let captions = batch["caption"].as_string::<i32>().iter().map(|text| text.unwrap().to_string());
            let mut captions: Vec<String> = captions.collect();
            captions[row] = caption.into();
            columns[schema.index_of("caption").unwrap()] = Arc::new(StringArray::from(captions));
        }
        let v1 = RecordBatch::try_new(schema, columns).unwrap();
        write_parquet(&root.join(in_release(shard, OLD_RELEASE).unwrap()), &v1, None);
    }

    fn shards(folder: &Path, prefixes: &[&str], lists: Vec<PathBuf>) -> Arguments {
        Arguments {
            prefixes: prefixes.iter().map(|prefix| prefix.to_string()).collect(),
            store: StoreOptions {
                bucket: None,
                region: String::new(),
                input: Some(folder.join("in")),
                output: Some(folder.join("out")),
            },
            state: folder.join("state"),
            lists,
            rate: None,
            memory: None,
            threads: NonZeroUsize::new(2),
        }
    }

    fn rekey(arguments: Arguments) -> Result<()> {
        rekey_shards(arguments, &mut Footprint::start())
    }

    fn renamed_files(state: &Path) -> Vec<PathBuf> {
        let store = Store::Folder { input: state.into(), output: state.into() };
        RekeyPass::open(state, &[], &store).unwrap().0.renamed_files().unwrap()
    }

    fn written_list(folder: &Path, list: &Path) -> std::io::Result<String> {
        fs::read_to_string(folder.join("state").join(LISTS).join(list.strip_prefix("/").unwrap()))
    }

    fn has_page_index(path: &Path) -> bool {
        let reader = ParquetRecordBatchReaderBuilder::try_new(File::open(path).unwrap()).unwrap();
        let chunks = reader.metadata().row_groups().iter().flat_map(|group| group.columns());
        chunks.clone().any(|chunk| chunk.column_index_offset().is_some() || chunk.offset_index_offset().is_some())
    }

    #[test]
    fn lists_are_named_by_shard_row_and_new_key_once_their_datasets_are_rekeyed() {
        let folder = tempfile::tempdir().unwrap();
        let (input, output) = (folder.path().join("in"), folder.path().join("out"));
        let old_keys = write_packed_shard(&input, SHARD, 0xabc0, Naming::Named);
        let other_keys = write_packed_shard(&input, OTHER, 0xdef0, Naming::Named);
        write_v1(&input, SHARD, 1, &old_keys[1]);
        let names = fingerprint_rows(&input.join(SHARD), &[1]).unwrap();

        // A frozen test of each set, which keeps its keys; the record of a withheld row; a text set
        // outside the run, with no keys; and a list kept beside the shards in the store
        let frozen = "set/v4/test/frozen-00000.parquet";
        let frozen_batch = RecordBatch::try_from_iter([("key", texts(&["https://x/1"])), ("caption", texts(&["one"]))]);
        write_parquet(&input.join(frozen), &frozen_batch.unwrap(), None);
        let frozen_fingerprint = fingerprint_rows(&input.join(frozen), &[0]).unwrap()[&0].fingerprint.clone();
        let frozen_test = "other/v4/test/frozen-00000.parquet";
        let frozen_test_batch = RecordBatch::try_from_iter([("key", texts(&["00000000000000aa"]))]);
        write_parquet(&input.join(frozen_test), &frozen_test_batch.unwrap(), None);
        let record = "set/v4/test/excluded-overlap-all-00000.parquet";
        let shard = read(&input.join(SHARD));
        let record_batch = RecordBatch::try_from_iter([
            ("key", texts(&["000000000000beef"])),
            (OFFSET, shard[OFFSET].slice(2, 1)),
            (LENGTH, shard[LENGTH].slice(2, 1)),
            ("caption", texts(&["withheld"])),
        ]);
        write_parquet(&input.join(record), &record_batch.unwrap(), None);
        let text_set = "texts/v4/train/all-00000.parquet";
        let text_batch = RecordBatch::try_from_iter([("english", texts(&["hello"]))]);
        write_parquet(&input.join(text_set), &text_batch.unwrap(), None);
        let stored = "set/v4/annotations/captions-of-v2.parquet";
        let stored_batch = RecordBatch::try_from_iter([
            ("key", texts(&[&old_keys[1]])),
            ("item", uuid_column(1)),
            ("text", texts(&["v2"])),
            ("name", texts(&[&in_release(SHARD, OLD_RELEASE).unwrap()])),
            ("row", Arc::new(Int64Array::from(vec![1]))),
            ("rows", Arc::new(Int64Array::from(vec![99]))),
        ]);
        write_parquet(&input.join(stored), &stored_batch.unwrap(), None);

        let path = |name: &str| folder.path().join(name);
        let [cut, captions, once, both] = ["cut.tsv", "new.parquet", "once.tsv", "both.tsv"].map(path);
        let [verdicts, overlap, deleted] = ["verdicts.tsv", "overlap.tsv", "deleted.tsv"].map(path);
        let header = "shard\trow\tkey\trow_sha256\tnote";
        let kept_line = format!("{frozen}\t0\thttps://x/1\t{frozen_fingerprint}\tkept\n");
        let listed = format!("{SHARD}\t1\t{}\t{}\t\"a\tb\"\n", names[&1].key, names[&1].fingerprint);
        fs::write(&cut, format!("{header}\n{listed}{kept_line}")).unwrap();
        fs::write(&once, format!("key\ttext\n{}\tx\n", old_keys[1])).unwrap();
        fs::write(&both, format!("shard\trow\n{SHARD}\t1\n{OTHER}\t2\n{text_set}\t0\n")).unwrap();
        fs::write(
            &verdicts,
            format!("shard\trow\ttest_key\n{SHARD}\t1\t{}\n{SHARD}\t1\t00000000000000aa\n", other_keys[1]),
        )
        .unwrap();
        fs::write(&overlap, format!("shard\tkey\tnote\n{SHARD}\t000000000000beef\tx\n")).unwrap();
        let v2 = "set/v2/train/all-00000.parquet";
        let deleted_text = format!("shard\trow\tkey\r\n{v2}\t7\t{}\r\n{v2}\t9\t1111111111111111\r\n", old_keys[1]);
        fs::write(&deleted, deleted_text).unwrap();
        let captions_batch = RecordBatch::try_from_iter([
            ("shard", texts(&[SHARD])),
            ("key", texts(&[&names[&1].key])),
            ("row_sha256", texts(&[&names[&1].fingerprint])),
            ("text", texts(&["zwei"])),
            ("test_key", Arc::new(StringArray::from(vec![None::<&str>])) as ArrayRef),
        ]);
        write_parquet(&captions, &captions_batch.unwrap(), None);
        let in_store = PathBuf::from(format!("s3://bucket/{stored}"));
        let lists = vec![
            cut.clone(),
            captions.clone(),
            once.clone(),
            both.clone(),
            verdicts.clone(),
            overlap.clone(),
            deleted.clone(),
            in_store,
        ];
        // A list may name a row of a split that the run leaves out
        assert!(rekey(shards(folder.path(), &["set/v4/test"], lists.clone())).is_err());
        assert!(!output.exists());
        // The text set comes last, and holds none of the rows that its keys name
        rekey(shards(folder.path(), &["set/v4", "other/v4", "texts/v4"], lists)).unwrap();

        let (old, new) = (read(&input.join(SHARD)), read(&output.join(SHARD)));
        let groups = |path: &Path| {
            let reader = ParquetRecordBatchReaderBuilder::try_new(File::open(path).unwrap()).unwrap();
            reader.metadata().row_groups().iter().map(|group| group.num_rows()).collect::<Vec<_>>()
        };
        assert_eq!(groups(&output.join(SHARD)), groups(&input.join(SHARD)));
        for name in [OFFSET, LENGTH, "caption", "item", "source"] {
            assert_eq!(&old[name], &new[name], "{name}");
        }
        for (row, bytes) in PICTURES.iter().enumerate() {
            assert_eq!(new[KEY].as_fixed_size_binary().value(row), sz::Sha256::hash(bytes));
        }
        assert!(has_page_index(&input.join(SHARD)) && !has_page_index(&output.join(SHARD)));

        // Each list names its rows by shard, row and new key, with the new fingerprint, every other
        // byte kept, and no record of the pass left behind
        let new = fingerprint_rows(&output.join(SHARD), &[1]).unwrap();
        let (key, fingerprint) = (&new[&1].key, &new[&1].fingerprint);
        let other = fingerprint_rows(&output.join(OTHER), &[1, 2]).unwrap();
        let expected = format!("{header}\n{SHARD}\t1\t{key}\t{fingerprint}\t\"a\tb\"\n{kept_line}");
        assert_eq!(written_list(folder.path(), &cut).unwrap(), expected);
        let expected = format!("key\ttext\tshard\trow\n{key}\tx\t{SHARD}\t1\n");
        assert_eq!(written_list(folder.path(), &once).unwrap(), expected);
        let (other_key, other_fingerprint) = (&other[&2].key, &other[&2].fingerprint);
        let (row, other_row) =
            (format!("{SHARD}\t1\t{key}\t{fingerprint}"), format!("{OTHER}\t2\t{other_key}\t{other_fingerprint}"));
        let expected = format!("shard\trow\tkey\trow_sha256\n{row}\n{other_row}\n{text_set}\t0\t\t\n");
        assert_eq!(written_list(folder.path(), &both).unwrap(), expected);
        let test_key = &other[&1].key;
        let named = |test: &str| format!("{SHARD}\t1\t{test}\t{key}\t{fingerprint}\n");
        let expected =
            format!("shard\trow\ttest_key\tkey\trow_sha256\n{}{}", named(test_key), named("00000000000000aa"));
        assert_eq!(written_list(folder.path(), &verdicts).unwrap(), expected);
        let withheld = fingerprint_rows(&output.join(record), &[0]).unwrap();
        let expected = format!("shard\tkey\tnote\trow\n{record}\t{}\tx\t0\n", withheld[&0].key);
        assert_eq!(written_list(folder.path(), &overlap).unwrap(), expected);
        assert_eq!(written_list(folder.path(), &deleted).unwrap(), format!("shard\trow\tkey\r\n{SHARD}\t1\t{key}\r\n"));
        let captions_path = folder.path().join("state").join(LISTS).join(captions.strip_prefix("/").unwrap());
        let written_captions = read(&captions_path);
        assert_eq!(written_captions[KEY].as_fixed_size_binary().value(0), sz::Sha256::hash(PICTURES[1]));
        assert_eq!(written_captions["row_sha256"].as_string::<i32>().value(0), fingerprint);
        assert_eq!(written_captions["row"].as_primitive::<arrow::datatypes::UInt64Type>().value(0), 1);
        assert!(written_captions["test_key"].is_null(0));
        assert!(!has_page_index(&captions_path));
        assert!(renamed_files(&folder.path().join("state")).is_empty());

        // The list in the store holds the new key as the shards do, and keeps its other columns
        let stored = read(&output.join(stored));
        assert_eq!(stored[KEY].as_fixed_size_binary().value(0), sz::Sha256::hash(PICTURES[1]));
        assert_eq!(&stored["item"], &uuid_column(1));
        assert_eq!(stored["name"].as_string::<i32>().value(0), SHARD);
        assert_eq!(["row", "rows"].map(|name| stored[name].as_primitive::<Int64Type>().value(0)), [1, 3]);
        assert_eq!(stored.schema().fields().len(), 6);
    }

    #[test]
    fn a_clip_is_found_by_its_key_and_start_and_a_gone_one_is_dropped() {
        let folder = tempfile::tempdir().unwrap();
        let (input, output) = (folder.path().join("in"), folder.path().join("out"));
        let films: [&[u8]; 3] = [b"film one", b"film two", b"film three"];
        let clips = RecordBatch::try_from_iter([
            ("key", texts(&["00000000000c11b0"; 3])),
            (START, Arc::new(Float64Array::from(vec![0.0, 5.0, 10.0])) as ArrayRef),
            ("mp4", Arc::new(BinaryArray::from(films.to_vec()))),
            ("caption", texts(&["a", "b", "c"])),
            ("item", uuid_column(3)),
            ("source", uuid_column(3)),
        ]);
        write_parquet(&input.join("clips/v4/train/all-00000.parquet"), &clips.unwrap(), None);

        // The translator's table, with its own metadata and a claim beside it
        let table = folder.path().join("translate/v2/captions-clips.parquet");
        let batch = RecordBatch::try_from_iter([
            // A shard `v4` holds again names its row there, and one it lost leaves its key to find
            ("name", texts(&["clips/v1/train/all-00000.parquet", "clips/v1/train/all-00009.parquet"])),
            ("row", Arc::new(Int64Array::from(vec![1, 41])) as ArrayRef),
            ("rows", Arc::new(Int64Array::from(vec![99, 99]))),
            ("key", texts(&["00000000000c11b0@5.000", "00000000000c11b0@99"])),
            ("language", texts(&["de", "de"])),
        ]);
        let counts = KeyValue::new("counts".into(), "2".to_string());
        let properties = WriterProperties::builder().set_key_value_metadata(Some(vec![counts])).build();
        write_parquet(&table, &batch.unwrap(), Some(properties));
        fs::write(table.with_extension("parquet.claim"), "taken").unwrap();
        let lines = folder.path().join("clips.tsv");
        fs::write(&lines, "name\tkey\tlanguage\nclips/v1/train/all-00000.parquet\t00000000000c11b0@5.000\tde\n")
            .unwrap();
        rekey(shards(folder.path(), &["clips/v4"], vec![table.clone(), lines.clone()])).unwrap();
        let key: String = sz::Sha256::hash(films[1]).iter().map(|byte| format!("{byte:02x}")).collect();
        let expected = format!("name\tkey\tlanguage\trow\nclips/v4/train/all-00000.parquet\t{key}\tde\t1\n");
        assert_eq!(written_list(folder.path(), &lines).unwrap(), expected);

        let rewritten = folder.path().join("state").join(LISTS).join(table.strip_prefix("/").unwrap());
        let batch = read(&rewritten);
        let names: Vec<_> = batch.schema().fields().iter().map(|field| field.name().clone()).collect();
        assert_eq!(names, ["name", "row", "rows", "key", "language"]);
        assert_eq!(batch.num_rows(), 1);
        assert_eq!(batch["name"].as_string::<i32>().value(0), "clips/v4/train/all-00000.parquet");
        let numbers = |name: &str| batch[name].as_primitive::<Int64Type>().value(0);
        assert_eq!([numbers("row"), numbers("rows")], [1, 3]);
        assert_eq!(batch[KEY].as_fixed_size_binary().value(0), sz::Sha256::hash(films[1]));
        let reader = ParquetRecordBatchReaderBuilder::try_new(File::open(&rewritten).unwrap()).unwrap();
        let pairs = reader.metadata().file_metadata().key_value_metadata().unwrap();
        assert!(pairs.iter().any(|pair| pair.key == "counts" && pair.value.as_deref() == Some("2")));
        assert_eq!(fs::read_to_string(rewritten.with_extension("parquet.claim")).unwrap(), "taken");
        assert!(output.join("clips/v4/train/all-00000.parquet").exists());
    }

    #[test]
    fn a_stale_fingerprint_resolves_through_v1_and_a_wrong_one_refuses_only_its_list() {
        let folder = tempfile::tempdir().unwrap();
        let input = folder.path().join("in");
        let old_keys = write_packed_shard(&input, SHARD, 0xabc0, Naming::Named);
        write_v1_with(&input, SHARD, 1, &old_keys[1], Some("two, as v1 had it"));
        let v1 = fingerprint_rows(&input.join(in_release(SHARD, OLD_RELEASE).unwrap()), &[1]).unwrap();
        let shard = read(&input.join(SHARD));
        let record = RecordBatch::try_from_iter([
            ("key", texts(&[&old_keys[0]])),
            (OFFSET, shard[OFFSET].slice(2, 1)),
            (LENGTH, shard[LENGTH].slice(2, 1)),
            ("caption", texts(&["withheld"])),
        ]);
        write_parquet(&input.join("set/v4/test/excluded-overlap-all-00000.parquet"), &record.unwrap(), None);
        let path = |name: &str| folder.path().join(name);
        let [ambiguous, digest] = ["ambiguous.tsv", "digest.tsv"].map(path);
        fs::write(&ambiguous, format!("shard\tkey\n{SHARD}\t{}\n", old_keys[0])).unwrap();
        fs::write(&digest, format!("shard\tkey\n{SHARD}\t{}\n", "ab".repeat(32))).unwrap();
        let [stale, wrong, twice, notes] = ["stale.tsv", "wrong.tsv", "twice.tsv", "notes.jsonl"].map(path);
        let unprinted = path("unprinted.tsv");
        let v1_shard = in_release(SHARD, OLD_RELEASE).unwrap();
        fs::write(&unprinted, format!("shard\trow\tkey\trow_sha256\n{v1_shard}\t1\t{}\t0\n", old_keys[1])).unwrap();
        fs::write(&stale, format!("shard\trow\trow_sha256\n{SHARD}\t1\t{}\n", v1[&1].fingerprint)).unwrap();
        fs::write(&wrong, format!("shard\trow\trow_sha256\n{SHARD}\t1\t0123456789abcdef\n")).unwrap();
        fs::write(&twice, format!("key\n{}\n", old_keys[0])).unwrap();
        fs::write(&notes, "{\"key\": \"x\"}\n").unwrap();
        let lists = vec![stale.clone(), wrong.clone(), twice.clone(), notes.clone(), unprinted.clone()];
        let lists = [lists, vec![ambiguous.clone(), digest.clone()]].concat();
        assert!(rekey(shards(folder.path(), &["set/v4"], lists)).is_err());

        // The shard is rekeyed whatever its lists say, and the stale list names its row anew
        assert!(folder.path().join("out").join(SHARD).exists());
        let new = fingerprint_rows(&folder.path().join("out").join(SHARD), &[1]).unwrap();
        let expected = format!("shard\trow\trow_sha256\tkey\n{SHARD}\t1\t{}\t{}\n", new[&1].fingerprint, new[&1].key);
        assert_eq!(written_list(folder.path(), &stale).unwrap(), expected);
        // A row a list did not fingerprint gets its fingerprint now
        let expected = format!("shard\trow\tkey\trow_sha256\n{SHARD}\t1\t{}\t{}\n", new[&1].key, new[&1].fingerprint);
        assert_eq!(written_list(folder.path(), &unprinted).unwrap(), expected);
        assert!(written_list(folder.path(), &wrong).is_err() && written_list(folder.path(), &twice).is_err());
        let refused = |list: &Path| written_list(folder.path(), &list.with_extension("tsv.refused.tsv")).unwrap();
        assert!(refused(&wrong).contains("neither in v4 nor in v1"), "{}", refused(&wrong));
        assert!(refused(&twice).contains("names several rows"), "{}", refused(&twice));
        // A key twice in its shard is not found in its record instead, and a new key is no old one
        assert!(refused(&ambiguous).contains("names several rows"), "{}", refused(&ambiguous));
        assert!(refused(&digest).contains("is a new one already"), "{}", refused(&digest));
        let store = Store::Folder { input: folder.path().join("in"), output: folder.path().join("out") };
        let (pass, mut journal) = RekeyPass::open(&folder.path().join("state"), &[], &store).unwrap();
        let mut transfers = Transfers::new(&store);
        let (lists, refused) = pass.read_lists(&mut transfers, &[notes], None, &mut journal).unwrap();
        assert!(lists.is_empty() && refused == 1);
    }

    #[test]
    fn a_rerun_skips_finished_shards_and_finds_listed_rows_again() {
        let folder = tempfile::tempdir().unwrap();
        let (root, state) = (folder.path().join("store"), folder.path().join("state"));
        let old_keys = write_packed_shard(&root, SHARD, 0xabc0, Naming::Named);
        let other_keys = write_packed_shard(&root, OTHER, 0xdef0, Naming::Named);
        write_v1(&root, SHARD, 1, &old_keys[1]);
        write_v1(&root, OTHER, 1, "ffffffffffffffff");
        let list = folder.path().join("both.tsv");
        fs::write(&list, format!("key\ttext\n{}\tx\n{}\ty\n", old_keys[1], other_keys[1])).unwrap();
        let notes = "set/v4/annotations/notes.parquet";
        let notes_batch = RecordBatch::try_from_iter([("key", texts(&[&old_keys[1]])), ("text", texts(&["x"]))]);
        write_parquet(&root.join(notes), &notes_batch.unwrap(), None);
        let in_place = || Arguments {
            prefixes: vec!["set/v4".into(), "other/v4".into()],
            store: StoreOptions {
                bucket: None,
                region: String::new(),
                input: Some(root.clone()),
                output: Some(root.clone()),
            },
            state: state.clone(),
            lists: vec![list.clone(), PathBuf::from(format!("s3://bucket/{notes}"))],
            rate: None,
            memory: None,
            threads: NonZeroUsize::new(2),
        };
        assert!(rekey(in_place()).is_err());
        assert!(written_list(folder.path(), &list).is_err());

        // `other` is fixed, and the records of the first run are lost, so the rerun reads the shard
        // that it skips as it stands
        write_v1(&root, OTHER, 1, &other_keys[1]);
        assert!(!renamed_files(&state).is_empty());
        renamed_files(&state).into_iter().for_each(|path| fs::remove_file(path).unwrap());
        // Nor did the line reach the journal that says the list in the store was replaced
        let journal = fs::read_to_string(state.join(JOURNAL)).unwrap();
        let lines = journal.split_inclusive('\n').filter(|line| !line.contains(&format!("\t{notes}\t")));
        fs::write(state.join(JOURNAL), lines.collect::<String>()).unwrap();
        rekey(in_place()).unwrap();
        let journal = fs::read_to_string(state.join(JOURNAL)).unwrap();
        assert_eq!(journal.lines().filter(|line| line.contains(&format!("\t{SHARD}\t"))).count(), 1);
        let [set, other] =
            [SHARD, OTHER].map(|shard| fingerprint_rows(&root.join(shard), &[1]).unwrap()[&1].key.clone());
        let expected = format!("key\ttext\tshard\trow\n{set}\tx\t{SHARD}\t1\n{other}\ty\t{OTHER}\t1\n");
        assert_eq!(written_list(folder.path(), &list).unwrap(), expected);
        // The list in the store was replaced by the first run, which the second does not read again
        let set_key = fingerprint_rows(&root.join(SHARD), &[1]).unwrap()[&1].key.clone();
        let stored = read(&root.join(notes));
        let mut digits = [0; 64];
        parquet_and_tar_shards::write_hex(stored[KEY].as_fixed_size_binary().value(0), &mut digits);
        assert_eq!(std::str::from_utf8(&digits).unwrap(), set_key);
    }

    #[test]
    fn a_shard_that_is_not_replaced_gives_its_lists_no_new_keys() {
        let folder = tempfile::tempdir().unwrap();
        let input = folder.path().join("in");
        let old_keys = write_packed_shard(&input, SHARD, 0xabc0, Naming::Named);
        write_v1(&input, SHARD, 1, &old_keys[1]);
        let list = folder.path().join("rows.tsv");
        fs::write(&list, format!("shard\trow\n{SHARD}\t1\n")).unwrap();
        // A folder where the new shard would go refuses its replacement, on every run
        fs::create_dir_all(folder.path().join("out").join(SHARD).join("taken")).unwrap();
        for _ in 0..2 {
            assert!(rekey(shards(folder.path(), &["set/v4"], vec![list.clone()])).is_err());
            assert!(written_list(folder.path(), &list).is_err());
        }
        let refused = written_list(folder.path(), &list.with_extension("tsv.refused.tsv")).unwrap();
        assert!(refused.contains("was not rekeyed"), "{refused}");
    }

    #[test]
    fn a_separate_output_folder_gets_every_object_again_on_a_rerun() {
        let folder = tempfile::tempdir().unwrap();
        let (input, output) = (folder.path().join("in"), folder.path().join("out"));
        write_packed_shard(&input, SHARD, 0xabc0, Naming::Named);
        rekey(shards(folder.path(), &["set/v4"], Vec::new())).unwrap();
        // The output lost its shard, and the input holds the archive renamed before
        let tar = SHARD.replace(".parquet", ".tar");
        fs::remove_file(output.join(SHARD)).unwrap();
        fs::rename(output.join(&tar), input.join(&tar)).unwrap();
        rekey(shards(folder.path(), &["set/v4"], Vec::new())).unwrap();
        assert!(output.join(SHARD).exists() && output.join(&tar).exists());
    }

    #[test]
    fn a_finished_dataset_that_no_list_names_is_not_read() {
        let folder = tempfile::tempdir().unwrap();
        let root = folder.path().join("store");
        write_packed_shard(&root, SHARD, 0xabc0, Naming::Named);
        write_packed_shard(&root, OTHER, 0xdef0, Naming::Named);
        let list = folder.path().join("rows.tsv");
        fs::write(&list, format!("shard\trow\n{OTHER}\t1\n")).unwrap();
        let in_place = || Arguments {
            prefixes: vec!["set/v4".into(), "other/v4".into()],
            store: StoreOptions {
                bucket: None,
                region: String::new(),
                input: Some(root.clone()),
                output: Some(root.clone()),
            },
            state: folder.path().join("state"),
            lists: vec![list.clone()],
            rate: None,
            memory: None,
            threads: NonZeroUsize::new(2),
        };
        rekey(in_place()).unwrap();
        // `v1` is not read for a finished shard that no list names, so it need not be Parquet
        let v1 = root.join(in_release(SHARD, OLD_RELEASE).unwrap());
        fs::create_dir_all(v1.parent().unwrap()).unwrap();
        fs::write(v1, "no Parquet").unwrap();
        rekey(in_place()).unwrap();
        let other = &fingerprint_rows(&root.join(OTHER), &[1]).unwrap()[&1];
        let expected = format!("shard\trow\tkey\trow_sha256\n{OTHER}\t1\t{}\t{}\n", other.key, other.fingerprint);
        assert_eq!(written_list(folder.path(), &list).unwrap(), expected);
        // Another file at the path of a finished shard is not that shard
        fs::write(root.join(SHARD), "no Parquet").unwrap();
        assert!(rekey(in_place()).is_err());
    }

    #[test]
    fn a_shard_that_lost_a_row_since_v1_takes_no_key_by_its_place() {
        let folder = tempfile::tempdir().unwrap();
        let input = folder.path().join("in");
        let old_keys = write_packed_shard(&input, SHARD, 0xabc0, Naming::Named);
        write_v1(&input, SHARD, 1, &old_keys[1]);
        rekey(shards(folder.path(), &["set/v4"], Vec::new())).unwrap();
        let rekeyed = read(&folder.path().join("out").join(SHARD));
        write_parquet(&input.join(SHARD), &rekeyed.slice(1, 2), None);
        let list = folder.path().join("rows.tsv");
        fs::write(&list, format!("key\n{}\n", old_keys[1])).unwrap();
        assert!(rekey(shards(folder.path(), &["set/v4"], vec![list.clone()])).is_err());
        assert!(written_list(folder.path(), &list).is_err());
    }

    #[test]
    fn a_rerun_after_a_stop_finds_rows_by_shard_and_key_without_v1() {
        let folder = tempfile::tempdir().unwrap();
        let root = folder.path().join("store");
        let second = "set/v4/train/all-00001.parquet";
        let old_keys = write_packed_shard(&root, SHARD, 0xabc0, Naming::Named);
        // The second shard is refused, so the first run ends with the first replaced and no list
        write_packed_shard(&root, second, 0xdef0, Naming::Withheld);
        let list = folder.path().join("rows.tsv");
        let line = |key: &str| format!("shard\tkey\n{SHARD}\t{key}\n{second}\t000000000000def1\n");
        fs::write(&list, line(&old_keys[1])).unwrap();
        let in_place = || {
            let mut arguments = shards(folder.path(), &["set/v4"], vec![list.clone()]);
            (arguments.store.input, arguments.store.output) = (Some(root.clone()), Some(root.clone()));
            arguments
        };
        assert!(rekey(in_place()).is_err());
        assert!(written_list(folder.path(), &list).is_err());
        write_packed_shard(&root, second, 0xdef0, Naming::Named);
        rekey(in_place()).unwrap();
        let [first, other] =
            [SHARD, second].map(|shard| fingerprint_rows(&root.join(shard), &[1]).unwrap()[&1].key.clone());
        let expected = format!("shard\tkey\trow\n{SHARD}\t{first}\t1\n{second}\t{other}\t1\n");
        assert_eq!(written_list(folder.path(), &list).unwrap(), expected);
    }

    #[test]
    fn a_list_written_again_is_refused_if_it_reads_differently() {
        let place = Place { shard: SHARD, row: 1, rows: 3 };
        let decide = |line: usize| match line {
            0 => Decision::Drop,
            _ => Decision::Replace(Replacement {
                new: Some(NewKey::new([7; 32], [b'a'; 16])),
                place: Some(place),
                test: None,
            }),
        };
        let columns = [("key", texts(&["x", "y", "z"])), ("text", texts(&["one", "two", "three"]))];
        let folder = tempfile::tempdir().unwrap();
        let path = folder.path().join("list.parquet");
        write_parquet(&path, &RecordBatch::try_from_iter(columns).unwrap(), None);
        let table = Bytes::from_static(b"key\ttext\nx\tone\ny\ttwo\nz\tthree\n");
        for (name, bytes) in [("list.parquet", fs::read(&path).unwrap().into()), ("list.tsv", table)] {
            let list = List::parse(Path::new(name), bytes).unwrap();
            let Rendered::Written { bytes, .. } = list.render(decide, Columns::InPlace).unwrap() else { panic!() };
            let bytes = Bytes::from(bytes);
            list.prove(&bytes, decide).unwrap();
            // A list that kept a row whose line is dropped, and one with another key
            assert!(list.prove(&bytes, |line| decide(line + 1)).is_err(), "{name}");
            let other = |_: usize| Decision::Replace(Replacement { new: None, place: None, test: None });
            assert!(list.prove(&bytes, |line| if line == 0 { Decision::Drop } else { other(line) }).is_err(), "{name}");
        }
    }

    #[test]
    fn a_field_that_spells_no_number_or_key_is_refused() {
        assert_eq!(octal(b"0000644\0").unwrap(), 0o644);
        for field in [&b"\0\0\0\0"[..], b"+17\0", b"0009\0"] {
            assert!(octal(field).is_err(), "{field:?}");
        }
        let line = |key: &str| format!("{SHARD}\t1\t00000000000000aa\t0123456789abcdef\t-\t{key}\t0123456789abcdef");
        assert!(read_renamed_rows(&line(&"ab".repeat(32)), &mut RenamedRows::new()).is_ok());
        assert!(read_renamed_rows(&line("abc"), &mut RenamedRows::new()).is_err());
        assert_eq!([0.0625, -0.001, f64::NAN, f64::INFINITY].map(milliseconds), [Some(63), None, None, None]);
    }

    #[test]
    fn a_list_naming_v1_shards_finds_their_rows_in_v4() {
        let folder = tempfile::tempdir().unwrap();
        let input = folder.path().join("in");
        let old_keys = write_packed_shard(&input, SHARD, 0xabc0, Naming::Named);
        write_v1(&input, SHARD, 1, &old_keys[1]);
        // A shard rekeyed before with no `v1`, so a key not found elsewhere may be in it
        let before = "set/v4/train/all-00001.parquet";
        let digest = Arc::new(FixedSizeBinaryArray::try_from_iter([[9u8; 32]].iter()).unwrap()) as ArrayRef;
        write_parquet(&input.join(before), &RecordBatch::try_from_iter([("key", digest)]).unwrap(), None);
        let list = folder.path().join("script.tsv");
        let v1 = in_release(SHARD, OLD_RELEASE).unwrap();
        fs::write(
            &list,
            format!("shard\trow\tkey\trow_sha256\n{v1}\t1\t{}\t0\n{v1}\t2\t{}\t0\n", old_keys[1], old_keys[0]),
        )
        .unwrap();
        let placed = folder.path().join("placed.tsv");
        fs::write(&placed, format!("shard\trow\n{v1}\t1\n")).unwrap();
        rekey(shards(folder.path(), &["set/v4"], vec![list.clone(), placed.clone()])).unwrap();
        let new = fingerprint_rows(&folder.path().join("out").join(SHARD), &[1, 2]).unwrap();
        let line = |row: usize| format!("{SHARD}\t{row}\t{}\t{}\n", new[&row].key, new[&row].fingerprint);
        assert_eq!(
            written_list(folder.path(), &list).unwrap(),
            format!("shard\trow\tkey\trow_sha256\n{}{}", line(1), line(2))
        );
        // Without a key, its row alone says which it is
        assert_eq!(written_list(folder.path(), &placed).unwrap(), format!("shard\trow\tkey\trow_sha256\n{}", line(1)));
    }

    #[test]
    fn a_v1_mismatch_stops_its_set_and_a_shard_without_v1_is_rekeyed() {
        let folder = tempfile::tempdir().unwrap();
        let input = folder.path().join("in");
        write_packed_shard(&input, SHARD, 0xabc0, Naming::Named);
        write_packed_shard(&input, OTHER, 0xdef0, Naming::Named);
        write_v1(&input, SHARD, 1, "ffffffffffffffff");
        assert!(rekey(shards(folder.path(), &["set/v4", "other/v4"], Vec::new())).is_err());
        assert!(!folder.path().join("out").join(SHARD).exists());
        assert!(folder.path().join("out").join(OTHER).exists());
    }

    #[test]
    fn a_memory_ceiling_narrows_a_dataset_or_refuses_it_untouched() {
        let folder = tempfile::tempdir().unwrap();
        let (input, output) = (folder.path().join("in"), folder.path().join("out"));
        write_packed_shard(&input, SHARD, 0xabc0, Naming::Named);
        write_packed_shard(&input, OTHER, 0xdef0, Naming::Named);
        let tar = File::options().write(true).open(input.join(SHARD).with_extension("tar")).unwrap();
        tar.set_len(1 << 20).unwrap();
        let store = Store::Folder { input: input.clone(), output: output.clone() };
        let (pass, _) = RekeyPass::open(&folder.path().join("state"), &[], &store).unwrap();
        let [other, set] = pass.list_datasets(&store, "").unwrap().try_into().ok().unwrap();
        let held = 2 * set.shards[0].objects().map(|object| object.size).sum::<u64>();
        let count = |dataset, memory| {
            let threads = NonZeroUsize::new(8).unwrap();
            pass.count_workers(dataset, &store, threads, NonZeroU64::new(memory)).ok().map(NonZeroUsize::get)
        };
        assert_eq!([count(&set, 4 * held - 1), count(&other, 4 * held - 1)], [Some(3), Some(8)]);
        assert_eq!([count(&set, held), count(&set, held - 1), count(&set, 0)], [Some(1), None, Some(8)]);

        let mut arguments = shards(folder.path(), &["set/v4", "other/v4"], Vec::new());
        arguments.memory = NonZeroU64::new(held - 1);
        assert!(rekey(arguments).is_err());
        assert!(!output.join("set").exists() && output.join(OTHER).exists());
        assert_eq!(read_size("200G", 1024).unwrap().get(), 200 << 30);
    }

    #[test]
    fn an_own_withheld_shard_is_rekeyed_without_names_and_a_training_one_is_not() {
        let folder = tempfile::tempdir().unwrap();
        let (input, output) = (folder.path().join("in"), folder.path().join("out"));
        let withheld = "set/v4/test/excluded-00000.parquet";
        write_packed_shard(&input, withheld, 0xabc0, Naming::Withheld);
        write_packed_shard(&input, SHARD, 0xabd0, Naming::Withheld);
        assert!(rekey(shards(folder.path(), &["set/v4"], Vec::new())).is_err());
        assert!(!output.join(SHARD).exists());
        let reader = ParquetRecordBatchReaderBuilder::try_new(File::open(output.join(withheld)).unwrap()).unwrap();
        assert_eq!(reader.schema().field_with_name(KEY).unwrap().data_type(), &key_type());
        let schema = reader.schema();
        assert!(schema.column_with_name("item").is_none() && schema.column_with_name("source").is_none());
    }

    fn archive(header: fn() -> tar::Header, members: &[(&str, &[u8])]) -> Vec<u8> {
        let mut builder = tar::Builder::new(Vec::new());
        for (name, bytes) in members {
            let mut header = header();
            header.set_size(bytes.len() as u64);
            header.set_mode(0o644);
            builder.append_data(&mut header, name, *bytes).unwrap();
        }
        builder.into_inner().unwrap()
    }

    #[test]
    fn a_renamed_header_keeps_offsets_and_size() {
        let picture = vec![7u8; 700];
        let files = [("0123456789abcdef.jpg", &picture[..]), ("fedcba9876543210.png", &b"abc"[..])];
        for header in [tar::Header::new_ustar, tar::Header::new_gnu] {
            let old = archive(header, &files);
            let mut members = Vec::new();
            walk(&old, &mut members).unwrap();
            let mut keys = Vec::new();
            row_keys_and_fingerprints::sha256_many(
                &members.iter().map(|member| member.bytes(&old)).collect::<Vec<_>>(),
                &mut keys,
            )
            .unwrap();
            let new = rename_members(&old, &members, &keys).unwrap();
            prove_archive(&old, &new, &members, &keys, &mut Vec::new()).unwrap();

            assert_eq!(new.len(), old.len());
            let mut archive = tar::Archive::new(new.as_slice());
            for (entry, (bytes, extension)) in
                archive.entries().unwrap().zip([(&picture[..], "jpg"), (&b"abc"[..], "png")])
            {
                let entry = entry.unwrap();
                let offset = usize::try_from(entry.raw_file_position()).unwrap();
                assert_eq!(&old[offset..offset + bytes.len()], bytes);
                let mut digits = [0; 64];
                parquet_and_tar_shards::write_hex(&sz::Sha256::hash(bytes), &mut digits);
                let name = format!("{}.{extension}", std::str::from_utf8(&digits).unwrap());
                assert_eq!(entry.path().unwrap().to_str(), Some(name.as_str()));
                assert_eq!(entry.header().as_bytes()[257..265], old[offset - TAR_BLOCK + 257..][..8]);
            }
            assert_eq!([members[0].offset(), members[1].offset()], [512, 512 + 1024 + 512]);
        }
    }

    #[test]
    fn a_gnu_long_name_is_refused() {
        let name = format!("{}.jpg", "a".repeat(120));
        let old = archive(tar::Header::new_gnu, &[(name.as_str(), &b"abc"[..])]);
        let error = walk(&old, &mut Vec::new()).unwrap_err();
        assert!(format!("{error:#}").contains("GNU long name"), "{error:#}");
    }
}
