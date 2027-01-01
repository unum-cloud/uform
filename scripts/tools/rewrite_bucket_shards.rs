//! Rewrites the shards of a store in place: names their rows and changes them.
//!
//! `write` adds `item` and `source` to every shard that can enter a batch, and on the way it can:
//!
//! - withhold the listed rows, which go to the test split's record, by writing the shard whole;
//! - remove listed captions, each with its language, from rows that stay where they are;
//! - write new translations into caption lists, each in place of the older ones in its language;
//! - append the value columns of lists to the shards whose rows the lists name;
//! - read HTML character references, and give a text row its new name when the text that names it
//!   changes, which every row that points at the old name follows.
//!
//! A shard that loses no row keeps its old bytes: the changed and new columns follow them as pages,
//! then a footer that lists the chunks that count.
//!
//! `list-copies` makes the lists that leave one row for each item, with the texts of its copies.
//!
//! File: scripts/tools/rewrite_bucket_shards.rs
//! Author: Ash Vardanian
//! Date: December 27, 2026

use std::borrow::Cow;
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::fmt::{self, Display, Write as _};
use std::fs::{self, File};
use std::num::NonZeroUsize;
use std::ops::{AddAssign, Range};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Instant, SystemTime};

use anyhow::{Context, Result, bail, ensure};
use arrow::array::{
    Array, ArrayRef, AsArray, BooleanArray, FixedSizeBinaryArray, Int64Array, LargeListArray, ListArray, ListBuilder,
    RecordBatch, RecordBatchOptions, StringArray, StringBuilder, UInt32Array, new_empty_array, new_null_array,
};
use arrow::buffer::OffsetBuffer;
use arrow::compute::{cast, concat_batches, filter, filter_record_batch, interleave, take_record_batch};
use arrow::datatypes::{DataType, Field, FieldRef, Fields, Int64Type, Schema, SchemaRef};
use aws_sdk_s3::primitives::{DateTime, DateTimeFormat};
use bytes::Bytes;
use clap::{Args, Parser, Subcommand, ValueEnum};
use corpus_tools::library::bucket_or_folder_store::{
    self, FOOTER, JOURNAL, Journal, Object, Pieces, Store, StoreOptions, Stored, append_lines, open_lines,
    read_finished, read_footer, replaces_in_place, write_whole,
};
use corpus_tools::library::parquet_and_tar_shards;
use corpus_tools::library::parquet_and_tar_shards::LISTED_COLUMNS;
use corpus_tools::library::row_keys_and_fingerprints::{
    self, NAME_COLUMNS, Names, ORIGINAL, RowKind, Table, Uuid, fingerprint_rows_of, name_texts, printed_columns,
    read_hex,
};
use corpus_tools::library::text_columns_and_folding::{self, TRANSLATORS, TextRows};
use corpus_tools::library::worker_pools_and_footprint::{self, Footprint};
use forkunion as fu;
use parquet::arrow::arrow_reader::{
    ArrowReaderMetadata, ArrowReaderOptions, ParquetRecordBatchReaderBuilder, RowSelection,
};
use parquet::arrow::arrow_writer::{ArrowRowGroupWriterFactory, ArrowWriterOptions, compute_leaves};
use parquet::arrow::{ARROW_SCHEMA_META_KEY, ArrowSchemaConverter, ArrowWriter, ProjectionMask, encode_arrow_schema};
use parquet::basic::{Compression, ZstdLevel};
use parquet::column::writer::ColumnCloseResult;
use parquet::file::metadata::{
    ColumnChunkMetaData, FileMetaData, KeyValue, ParquetMetaData, ParquetMetaDataWriter, RowGroupMetaData,
};
use parquet::file::properties::{EnabledStatistics, WriterProperties};
use parquet::schema::types::{ColumnDescPtr, ColumnPath, SchemaDescPtr, SchemaDescriptor, Type};
use regex::Regex;

/// Objects up to this size are read whole, in one request.
const WHOLE: u64 = 16 << 20;
/// The lines of the journal of `write`: 15 fields before lists of new columns, 16 since.
const WRITTEN: Journal = Journal { verb: "write", fields: 15..=16, etag: 8 };

/// The name of a corpus stood under `source` before the UUIDs did.
const RENAMED: (&str, &str) = ("source", "corpus");
/// Where a release keeps the rows that a test holds too.
const WITHHELD: &str = "test/excluded-overlap-";
/// Where a release keeps the rows whose item another row shows.
const COPIES: &str = "source/copies/";
/// The columns that name a listed row, which every list of new columns has besides those to add.
const NAMING: [&str; 3] = ["shard", "row", "row_sha256"];
/// Columns that count rows of their own shard, and would point past a removed one.
const ROW_NUMBERS: [&str; 2] = ["partner_rows", "negative_indices"];

/// Rewrites shards in place: names their rows and changes them.
#[derive(Parser)]
struct Arguments {
    #[command(subcommand)]
    verb: Verb,
    /// Shards handled at once, by default one for each core that the process may use.
    #[arg(long, global = true)]
    threads: Option<NonZeroUsize>,
}

#[derive(Subcommand)]
enum Verb {
    /// Prints what `write` would do, refusing the shards and lists that `write` refuses before it
    /// writes, and writes nothing to the store. It reads footers, the columns that may change, and
    /// those that name rows.
    Plan(Request),
    /// Writes the names, the cuts, the captions and the columns into the store.
    Write(Request),
    /// Lists what `write` has to do for one row to stay of all that show the same item, and writes
    /// nothing to the store. A copy is listed to be cut only once the row that stays holds all that
    /// it has to give, so the texts are written first, and the lists then made again.
    ListCopies(CopiesRequest),
}

/// The shards of a pass, and what it changes in them.
#[derive(Args)]
struct Request {
    #[command(flatten)]
    store: StoreOptions,
    /// One shard that is in no corpus yet, replaced where it is.
    #[arg(long, conflicts_with_all = ["bucket", "input", "cuts", "copies", "captions", "new_captions", "new_columns", "read_references", "state", "prefixes"])]
    shard: Option<PathBuf>,
    /// Lists of rows to withhold: tab-separated, with the columns `shard`, `row` and `row_sha256`.
    #[arg(long, num_args = 1..)]
    cuts: Vec<PathBuf>,
    /// Lists of copies to cut, as `list-copies` makes them. They are kept under the release's
    /// `source`, since no test holds their items.
    #[arg(long, num_args = 1.., conflicts_with = "cuts")]
    copies: Vec<PathBuf>,
    /// Lists of captions to remove, each with its language, from rows that stay: as `--cuts`, with
    /// the columns `model`, `language` and `text` besides.
    #[arg(long, num_args = 1..)]
    captions: Vec<PathBuf>,
    /// Lists of new translations by `translategemma27b`, each written in place of all that its row
    /// has in that language: Parquet, with the columns `shard`, `row`, `key`, `row_sha256`,
    /// `model`, `language` and `text`. A shard without that translator's columns gets them.
    #[arg(long, num_args = 1.., conflicts_with_all = ["cuts", "copies", "read_references"])]
    new_captions: Vec<PathBuf>,
    /// Lists of new columns: Parquet, with the columns `shard`, `row` and `row_sha256`, and the
    /// columns to add, of any type. A row that no list names gets an empty list in a column of
    /// lists, and a null in any other.
    #[arg(long, num_args = 1.., conflicts_with_all = ["cuts", "copies", "read_references"])]
    new_columns: Vec<PathBuf>,
    /// What becomes of a listed column that a shard has already.
    #[arg(long, value_enum, default_value_t = Existing::Refuse)]
    existing: Existing,
    /// Reads HTML character references, as `&#39;`, in the captions of pictures, films and sounds,
    /// or in the columns given here, as in `--read-references=question,answer`, or with a prefix.
    /// A row that is named by such a text gets a new name.
    #[arg(long, value_name = "COLUMNS", num_args = 0..=1, require_equals = true, value_delimiter = ',')]
    read_references: Option<Vec<String>>,
    /// The column that names a text row, where the usual ones are not meant.
    #[arg(long)]
    text: Option<String>,
    /// Keeps the journal, whose shards a rerun skips, and the old footers. An extended shard is its
    /// old self again once it is cut to the old size less its footer's, and that footer follows.
    #[arg(long, required_unless_present = "shard")]
    state: Option<PathBuf>,
    /// Datasets, releases or shards; everything without one. Texts are read in the columns that
    /// follow a colon, as in `gooaq/v1:question,answer`.
    #[arg(value_parser = read_prefix)]
    prefixes: Vec<(String, Vec<String>)>,
}

/// The sets whose copies are listed, and where the lists go.
#[derive(Args)]
struct CopiesRequest {
    #[command(flatten)]
    store: StoreOptions,
    /// A new folder for the lists: a file under `columns` for each shard whose texts change, for
    /// `--new-columns` with `--existing replace`, then `copies.tsv` for `--copies`, and
    /// `emptied.tsv` with the shards that hold nothing but such copies, which no cut can empty.
    #[arg(long)]
    lists: PathBuf,
    /// Releases, as `vrsbench/v4`, of which only `train` is read. Of the rows that show one item
    /// the first stays, in the order of the releases given here, then of the shards and the rows.
    #[arg(required = true)]
    prefixes: Vec<String>,
}

fn read_prefix(argument: &str) -> Result<(String, Vec<String>)> {
    let Some((prefix, columns)) = argument.split_once(':') else { return Ok((argument.into(), Vec::new())) };
    ensure!(columns.split(',').all(|name| !name.is_empty()), "a column has no name");
    Ok((prefix.into(), columns.split(',').map(String::from).collect()))
}

/// Whether a pass changes the store.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Mode {
    Plan,
    Write,
}

/// Whether a pass reads HTML character references in texts.
#[derive(Clone, Copy, PartialEq, Eq)]
enum References {
    Kept,
    Read,
}

struct Pass {
    store: Store,
    cuts: Cuts,
    /// Where the cut rows are kept, `WITHHELD` or `COPIES`.
    records: &'static str,
    captions: Captions,
    additions: Additions,
    new_columns: NewColumns,
    references: References,
    /// The start of the keys, and the columns of texts to read under it.
    prefixes: Vec<(String, Vec<String>)>,
    renamed: Renamed,
    text: Option<String>,
    state: PathBuf,
    mode: Mode,
    /// The ETag that each finished object had, by its key.
    finished: HashMap<String, String>,
}

#[derive(Clone, Copy, Default)]
struct Total {
    shards: usize,
    skipped: usize,
    rows: usize,
    withheld: usize,
    /// Rows that lose captions, and the captions.
    edited: usize,
    captions: usize,
    /// Texts in which character references are read, and the rows that get another name for it.
    references: usize,
    names: usize,
    added: Counts,
    /// Rows that the lists of new columns name.
    given: usize,
    extended: usize,
    /// Shards whose `source` becomes `corpus`.
    renamed: usize,
    old_bytes: u64,
    new_bytes: u64,
    sent: u64,
}

impl Total {
    const COLUMNS: [&str; 15] = [
        "set",
        "kind",
        "shards",
        "shards skipped",
        "rows",
        "rows withheld",
        "rows edited",
        "captions removed",
        "texts read",
        "rows renamed",
        "shards extended",
        "shards whose source becomes corpus",
        "old bytes",
        "new bytes",
        "bytes sent",
    ];

    fn fields<'a>(&'a self, (set, kind): &'a (String, String)) -> [&'a dyn Display; 15] {
        [
            set,
            kind,
            &self.shards,
            &self.skipped,
            &self.rows,
            &self.withheld,
            &self.edited,
            &self.captions,
            &self.references,
            &self.names,
            &self.extended,
            &self.renamed,
            &self.old_bytes,
            &self.new_bytes,
            &self.sent,
        ]
    }

    /// Whether rows that stay change, besides getting their names.
    fn has_edits(&self) -> bool {
        self.captions + self.references + self.names + self.added.texts + self.given > 0
    }
}

impl AddAssign for Total {
    fn add_assign(&mut self, more: Self) {
        self.shards += more.shards;
        self.skipped += more.skipped;
        self.rows += more.rows;
        self.withheld += more.withheld;
        self.edited += more.edited;
        self.captions += more.captions;
        self.references += more.references;
        self.names += more.names;
        self.added += more.added;
        self.given += more.given;
        self.extended += more.extended;
        self.renamed += more.renamed;
        self.old_bytes += more.old_bytes;
        self.new_bytes += more.new_bytes;
        self.sent += more.sent;
    }
}

/// Frozen tests are compared by checksum, and nothing reads the rows withheld earlier.
fn can_enter_a_batch(key: &str) -> bool {
    let mut parts = key.split('/');
    let (Some(_), Some(_), Some("train" | "test" | "core"), Some(file), None) =
        (parts.next(), parts.next(), parts.next(), parts.next(), parts.next())
    else {
        return false;
    };
    file.ends_with(".parquet") && !file.starts_with("frozen") && !file.starts_with("excluded")
}

/// Whether the key is under one of the prefixes of a pass.
fn is_covered(prefixes: &[(String, Vec<String>)], key: &str) -> bool {
    prefixes.iter().any(|(prefix, _)| key.starts_with(prefix))
}

/// What `work` returns for each of `count` items, in their order, computed over the pool. What the
/// calls read and write is added to `footprint` after.
fn map_in_pool<T: Send>(
    pool: &mut fu::ThreadPool,
    count: usize,
    footprint: &mut Footprint,
    work: impl Fn(usize, &mut Footprint) -> Result<T> + Sync,
) -> Result<Vec<T>> {
    let done = worker_pools_and_footprint::map_in_order(pool, count, |at| {
        let mut moved = Footprint::start();
        work(at, &mut moved).map(|outcome| (outcome, moved))
    })?;
    let add = |done: Result<(T, Footprint)>| {
        let (outcome, moved) = done?;
        footprint.add(&moved);
        Ok(outcome)
    };
    done.into_iter().map(add).collect()
}

/// Appends a line for an object that the pass replaced.
fn write_journal(
    journal: &mut File,
    key: &str,
    kind: &str,
    total: &Total,
    old: Option<&Object>,
    new: &Stored,
) -> Result<()> {
    let now = DateTime::from(SystemTime::now()).fmt(DateTimeFormat::DateTime)?;
    let Total { withheld, captions, references, names, given, .. } = total;
    let (rows, added) = (total.rows - withheld, total.added.texts);
    let (old_size, old_etag) = old.map_or((0, "-"), |old| (old.size, old.etag.as_str()));
    let Stored { size, etag, checksum, sent } = new;
    // Not by a `Table`, which would quote the ETags, as they hold quotes
    let line = format!(
        "{now}\t{key}\t{kind}\t{rows}\t{withheld}\t{old_size}\t{old_etag}\t{size}\t{etag}\t{checksum}\t{sent}\t{captions}\t{references}\t{names}\t{added}\t{given}\n"
    );
    append_lines(journal, &line)
}

impl Pass {
    /// A pass that changes nothing yet.
    fn without_changes(store: Store, state: PathBuf, mode: Mode) -> Self {
        Self {
            store,
            cuts: Cuts::new(),
            records: WITHHELD,
            captions: Captions::new(),
            additions: Additions::new(),
            new_columns: NewColumns::default(),
            references: References::Kept,
            prefixes: Vec::new(),
            renamed: Renamed::new(),
            text: None,
            state,
            mode,
            finished: HashMap::new(),
        }
    }

    /// The pass that a request describes, with its lists and the journal read.
    fn open(mode: Mode, request: &Request, state: &Path, threads: usize) -> Result<Self> {
        let mut prefixes = request.prefixes.clone();
        if prefixes.is_empty() {
            prefixes.push(Default::default());
        }
        let references = match &request.read_references {
            Some(columns) => {
                let without = prefixes.iter_mut().filter(|(_, given)| given.is_empty());
                without.for_each(|(_, given)| given.clone_from(columns));
                References::Read
            }
            None => References::Kept,
        };
        let has_columns = prefixes.iter().any(|(_, columns)| !columns.is_empty());
        ensure!(references == References::Read || !has_columns, "columns are given to read with `--read-references`");
        let (cuts, records) =
            if request.copies.is_empty() { (&request.cuts, WITHHELD) } else { (&request.copies, COPIES) };
        Ok(Self {
            store: request.store.open()?.shared_by(threads),
            cuts: read_cuts(cuts)?,
            records,
            captions: read_captions(&request.captions)?,
            additions: read_additions(&request.new_captions)?,
            new_columns: read_new_columns(&request.new_columns, request.existing)?,
            references,
            prefixes,
            renamed: Renamed::new(),
            text: request.text.clone(),
            state: state.into(),
            mode,
            finished: read_finished(&state.join(JOURNAL), &WRITTEN)?,
        })
    }

    /// Refuses lists of shards that are not there. A list may name shards outside this pass.
    fn check_lists(&self, shards: &[Object]) -> Result<()> {
        let listed = self.cuts.keys().chain(self.captions.keys()).chain(self.additions.keys());
        let listed = listed.chain(self.new_columns.keys()).filter(|key| is_covered(&self.prefixes, key));
        let keys: HashSet<&str> = shards.iter().map(|shard| shard.key.as_str()).collect();
        let unknown: Vec<_> = listed.filter(|key| !keys.contains(key.as_str())).collect();
        if let Some(first) = unknown.first() {
            bail!("the lists name {} shards that are not there, such as {first}", unknown.len());
        }
        Ok(())
    }

    fn list_shards(&self) -> Result<Vec<Object>> {
        let mut shards = BTreeMap::new();
        for (prefix, _) in &self.prefixes {
            let objects = self.store.list(prefix)?.into_iter().filter(|object| can_enter_a_batch(&object.key));
            shards.extend(objects.map(|object| (object.key.clone(), object)));
        }
        Ok(shards.into_values().collect())
    }

    fn read_footer(&self, object: &Object, footprint: &mut Footprint) -> Result<(Pieces, ArrowReaderMetadata, u64)> {
        let first = if object.size <= WHOLE { object.size } else { FOOTER };
        read_footer(object, first, |range| self.store.read(object, std::slice::from_ref(&range), footprint))
    }

    /// Reads these columns of these row groups, unless the object was read whole.
    fn read_columns(
        &self,
        object: &Object,
        pieces: Pieces,
        old: &ArrowReaderMetadata,
        mask: &ProjectionMask,
        groups: &[usize],
        footprint: &mut Footprint,
    ) -> Result<Pieces> {
        if pieces.parts[0].0 == 0 {
            return Ok(pieces);
        }
        let chunks = groups.iter().flat_map(|&group| old.metadata().row_group(group).columns().iter().enumerate());
        let ranges = chunks.filter(|(at, _)| mask.leaf_included(*at)).map(|(_, chunk)| chunk.byte_range());
        let ranges: Vec<_> = ranges.map(|(start, length)| start..start + length).collect();
        self.store.read(object, &ranges, footprint)
    }

    /// Refuses the shard unless each listed row is found to have the listed fingerprint, and the
    /// listed key if there is one. Returns the row groups with these rows, and the pieces that hold
    /// their printed columns.
    fn check_listed(
        &self,
        object: &Object,
        pieces: Pieces,
        old: &ArrowReaderMetadata,
        listed: &BTreeMap<usize, (Option<&str>, &str)>,
        footprint: &mut Footprint,
    ) -> Result<(Vec<usize>, Pieces)> {
        let groups = groups(old.metadata())?;
        let end = groups.last().map_or(0, |rows| rows.end);
        ensure!(listed.keys().all(|&row| row < end), "a listed row is past its last one");
        let is_edited = |group: &usize| listed.range(groups[*group].clone()).next().is_some();
        let edited: Vec<_> = (0..groups.len()).filter(is_edited).collect();
        let mask = printed_columns(old.schema(), old.parquet_schema());
        let pieces = self.read_columns(object, pieces, old, &mask, &edited, footprint)?;

        let builder = ParquetRecordBatchReaderBuilder::new_with_metadata(pieces.clone(), old.clone());
        let names = fingerprint_rows_of(builder, &listed.keys().copied().collect::<Vec<_>>())?;
        for (row, (key, fingerprint)) in listed {
            let found = &names[row];
            let key = key.unwrap_or(&found.key);
            ensure!(found.key == key, "row {row} is {} now, and {key} in the list", found.key);
            let found = &found.fingerprint;
            ensure!(found == fingerprint, "row {row} is {found} now, and {fingerprint} in the list");
        }
        Ok((edited, pieces))
    }

    /// Reads the printed columns of the row groups with these rows, once their fingerprints match.
    fn read_listed(
        &self,
        object: &Object,
        pieces: Pieces,
        old: &ArrowReaderMetadata,
        listed: &BTreeMap<usize, (Option<&str>, &str)>,
        footprint: &mut Footprint,
    ) -> Result<BTreeMap<usize, RecordBatch>> {
        let (edited, pieces) = self.check_listed(object, pieces, old, listed, footprint)?;
        let mask = printed_columns(old.schema(), old.parquet_schema());
        edited.into_iter().map(|group| Ok((group, read_group(&pieces, old, &mask, group)?))).collect()
    }

    /// The columns without the listed captions.
    fn remove_captions(
        &self,
        object: &Object,
        pieces: Pieces,
        old: &ArrowReaderMetadata,
        listed: &BTreeMap<usize, ListedCaptions>,
        footprint: &mut Footprint,
    ) -> Result<Edits> {
        let groups = groups(old.metadata())?;
        let rows = listed.iter().map(|(&row, listed)| (row, (None, listed.fingerprint.as_str()))).collect();
        let batches = self.read_listed(object, pieces, old, &rows, footprint)?;
        let edit =
            |(group, batch): (usize, RecordBatch)| Ok((group, without_listed(&batch, groups[group].start, listed)?));
        batches.into_iter().map(edit).collect()
    }

    /// Writes the new texts into the captions that stay. If the shard gains columns, every row
    /// group gets them.
    #[allow(clippy::too_many_arguments)]
    fn add_captions(
        &self,
        object: &Object,
        pieces: Pieces,
        old: &ArrowReaderMetadata,
        added: &BTreeMap<usize, Added>,
        gains: [bool; TRANSLATORS.len()],
        edits: &mut Edits,
        footprint: &mut Footprint,
    ) -> Result<Counts> {
        let rows = added.iter().map(|(&row, added)| (row, (Some(added.key.as_str()), added.fingerprint.as_str())));
        let mut batches = self.read_listed(object, pieces, old, &rows.collect(), footprint)?;
        let gains_any = gains.contains(&true);
        let mut counts = Counts { gained: usize::from(gains_any), ..Default::default() };
        for (group, rows) in groups(old.metadata())?.into_iter().enumerate() {
            let batch = match (batches.remove(&group), edits.get(&group)) {
                (Some(batch), Some(changed)) => replace_columns(&batch, changed)?,
                (Some(batch), None) => batch,
                (None, _) if gains_any => RecordBatch::try_new_with_options(
                    Arc::new(Schema::empty()),
                    Vec::new(),
                    &RecordBatchOptions::new().with_row_count(Some(rows.len())),
                )?,
                (None, _) => continue,
            };
            let (mut changed, more) = add_translations(&batch, rows.start, added, gains)?;
            counts += more;
            if let Some(removed) = edits.get(&group) {
                changed = merge_columns(removed, &changed)?;
            }
            edits.insert(group, changed);
        }
        Ok(counts)
    }

    /// Writes the listed columns into every row group, adds those that the shard did not have to
    /// `gained`, and returns how many of its rows the lists name.
    fn add_columns(
        &self,
        object: &Object,
        pieces: Pieces,
        old: &ArrowReaderMetadata,
        edits: &mut Edits,
        gained: &mut Vec<Field>,
        footprint: &mut Footprint,
    ) -> Result<usize> {
        let mut given = self.new_columns.given(&object.key, old.schema())?;
        let listed = self.new_columns.fingerprints(&object.key)?;
        self.check_listed(object, pieces, old, &listed, footprint)?;
        for (group, rows) in groups(old.metadata())?.into_iter().enumerate() {
            let changed = given.write(rows)?;
            let edit = match edits.get(&group) {
                Some(edit) => merge_columns(edit, &changed)?,
                None => changed,
            };
            edits.insert(group, edit);
        }
        gained.extend(given.gained());
        Ok(listed.len())
    }

    /// Reads the character references in the texts that stay, and returns how many had some.
    fn read_references(
        &self,
        object: &Object,
        pieces: Pieces,
        old: &ArrowReaderMetadata,
        cut: Option<&BTreeMap<usize, String>>,
        edits: &mut Edits,
        footprint: &mut Footprint,
    ) -> Result<usize> {
        let groups = groups(old.metadata())?;
        let roots = match self.given_columns(&object.key) {
            Some(columns) => columns.iter().map(|name| old.schema().index_of(name)).collect::<Result<Vec<_>, _>>()?,
            None => {
                let is_text = !row_keys_and_fingerprints::is_packed(old.schema())
                    && matches!(
                        RowKind::of(old.schema(), self.text.as_deref())?,
                        RowKind::Text(_) | RowKind::Translation
                    );
                ensure!(
                    !is_text,
                    "its texts are read only in columns that are given, as in `gooaq/v1:question,answer`"
                );
                let fields = old.schema().fields().iter().enumerate();
                fields.filter(|(_, field)| is_caption_column(field)).map(|(at, _)| at).collect()
            }
        };
        let mask = ProjectionMask::roots(old.parquet_schema(), roots);
        let every_group: Vec<_> = (0..groups.len()).collect();
        let pieces = self.read_columns(object, pieces, old, &mask, &every_group, footprint)?;
        let mut count = 0;
        for (group, rows) in groups.into_iter().enumerate() {
            let mut batch = read_group(&pieces, old, &mask, group)?;
            if let Some(changed) = edits.get(&group) {
                batch = replace_columns(&batch, changed)?;
            }
            let kept: BooleanArray = rows.map(|row| Some(!cut.is_some_and(|cut| cut.contains_key(&row)))).collect();
            let kept_count = read_references_of(&filter_record_batch(&batch, &kept)?)?.1;
            if kept_count > 0 {
                let (read, _) = read_references_of(&batch)?;
                let edit = match edits.get(&group) {
                    Some(changed) => merge_columns(changed, &read)?,
                    None => read,
                };
                edits.insert(group, edit);
                count += kept_count;
            }
        }
        Ok(count)
    }

    /// Reads the columns that name the rows.
    fn name_rows(
        &self,
        object: &Object,
        kind: &RowKind,
        pieces: Pieces,
        old: &ArrowReaderMetadata,
        footprint: &mut Footprint,
    ) -> Result<Names> {
        let schema = old.schema();
        let roots: Vec<_> = kind.columns().iter().map(|name| schema.index_of(name)).collect::<Result<_, _>>()?;
        let mask = ProjectionMask::roots(old.parquet_schema(), roots);
        let groups: Vec<_> = (0..old.metadata().num_row_groups()).collect();
        let pieces = self.read_columns(object, pieces, old, &mask, &groups, footprint)?;
        let mut names = Names::default();
        for batch in
            ParquetRecordBatchReaderBuilder::new_with_metadata(pieces, old.clone()).with_projection(mask).build()?
        {
            kind.name(&batch?, &mut names)?;
        }
        let rows = usize::try_from(old.metadata().file_metadata().num_rows())?;
        ensure!(names.items.len() == rows, "{} of {rows} rows are named", names.items.len());
        Ok(names)
    }

    /// Changes the shard as the pass says, and appends a line to `journal` for each object it
    /// replaces, right after it replaces it.
    fn handle(&self, object: &Object, footprint: &mut Footprint, journal: &mut File) -> Result<(String, Total)> {
        let key = &object.key;
        let mut total = Total { shards: 1, old_bytes: object.size, new_bytes: object.size, ..Default::default() };
        if replaces_in_place(&self.store) && self.finished.get(key) == Some(&object.etag) {
            return Ok(("finished before".into(), Total { skipped: 1, ..total }));
        }
        let (pieces, old, body) = self.read_footer(object, footprint)?;
        let mut target = target(&old)?;
        let (cut, listed, added) = (self.cuts.get(key), self.captions.get(key), self.additions.get(key));
        let given = self.new_columns.names(key);
        let rows = usize::try_from(old.metadata().file_metadata().num_rows())?;
        total.rows = rows;
        let reads = self.references == References::Read;
        if !target.adds && cut.is_none() && listed.is_none() && added.is_none() && !given && !reads {
            return Ok(("has both columns".into(), Total { skipped: 1, ..total }));
        }
        let kind = match target.adds {
            true => RowKind::of(old.schema(), self.text.as_deref())?.to_string(),
            false => "named before".into(),
        };
        total.withheld = cut.map_or(0, |cut| cut.len());
        if let Some(cut) = cut {
            self.check_cut(object, pieces.clone(), &old, cut, footprint)?;
        }
        let mut edits = match listed {
            Some(listed) => self.remove_captions(object, pieces.clone(), &old, listed, footprint)?,
            None => Edits::new(),
        };
        for (_, row) in listed.into_iter().flatten().filter(|(row, _)| !cut.is_some_and(|cut| cut.contains_key(row))) {
            total.edited += 1;
            total.captions += row.captions.len();
        }
        let mut gained = Vec::new();
        if let Some(added) = added {
            ensure!(!target.adds, "its rows have no names yet");
            // A shard gains the columns of each translator that a text names and it lacks.
            let mut gains = [false; TRANSLATORS.len()];
            for &(translator, _) in added.values().flat_map(|added| added.texts.values()) {
                let has = |name: &String| old.schema().column_with_name(name).is_some();
                gains[translator] = !translator_columns(translator).iter().any(has);
            }
            total.added = self.add_captions(object, pieces.clone(), &old, added, gains, &mut edits, footprint)?;
            for translator in (0..TRANSLATORS.len()).filter(|&translator| gains[translator]) {
                gained.extend(translator_columns(translator).iter().map(|name| list_field(name)));
            }
        }
        if given {
            ensure!(!target.adds, "its rows have no names yet");
            total.given = self.add_columns(object, pieces.clone(), &old, &mut edits, &mut gained, footprint)?;
        }
        if !gained.is_empty() {
            target = target_with(&old, gained)?;
        }
        if reads {
            total.references = self.read_references(object, pieces.clone(), &old, cut, &mut edits, footprint)?;
            total.names = self.rename(object, pieces.clone(), &old, cut, &mut edits, footprint)?;
        }
        if !target.adds && cut.is_none() && edits.is_empty() {
            return Ok(("nothing to change".into(), Total { skipped: 1, ..total }));
        }
        let drops = target.kept.len() < old.schema().fields().len();
        let extends = cut.is_none() && !drops;
        total.extended = usize::from(extends);
        total.renamed = usize::from(target.renames);
        let footer = pieces.parts[0].1.slice(usize::try_from(body - pieces.parts[0].0)?..);
        let named = match target.adds {
            true => {
                self.name_rows(object, &RowKind::of(old.schema(), self.text.as_deref())?, pieces, &old, footprint)?
            }
            false => Names::default(),
        };
        if self.mode == Mode::Plan {
            return Ok((kind, total));
        }

        write_whole(&self.state.join("footers").join(format!("{key}.footer")), &footer)?;
        let stored = if extends {
            let tail = tail(old.metadata(), &target, &named, &edits, body)?;
            let size = body + tail.len() as u64;
            check_written(Pieces { size, parts: vec![(body, tail.clone())] }, &named, &edits, rows)?;
            let stored = self.store.extend(object, body, tail.clone(), footprint)?;
            self.store.verify(key, &stored, &tail, footprint)?;
            stored
        } else {
            self.rewrite(object, &old, &target, named, cut.unwrap_or(&BTreeMap::new()), &edits, footprint, journal)?
        };
        write_journal(journal, key, &kind, &total, Some(object), &stored)?;
        Ok((kind, Total { new_bytes: stored.size, sent: stored.sent, ..total }))
    }

    #[allow(clippy::too_many_arguments)]
    fn rewrite(
        &self,
        object: &Object,
        old: &ArrowReaderMetadata,
        target: &Target,
        names: Names,
        rows: &BTreeMap<usize, String>,
        edits: &Edits,
        footprint: &mut Footprint,
        journal: &mut File,
    ) -> Result<Stored> {
        let folder = tempfile::tempdir_in(&self.state)?;
        let fetch = |object: &Object, name: &str, footprint: &mut Footprint| -> Result<PathBuf> {
            let path = folder.path().join(name);
            let pieces = self.store.read(object, std::slice::from_ref(&(0..object.size)), footprint)?;
            write_whole(&path, &pieces.parts[0].1)?;
            Ok(path)
        };
        let path = fetch(object, "old.parquet", footprint)?;
        let cut = Cut { bytes: bucket_or_folder_store::map(&path)?, old, rows, edits };
        let new = folder.path().join("new.parquet");
        let withheld = cut.write(target, &names, File::create(&new)?)?;
        let new = bucket_or_folder_store::map(&new)?;
        if target.adds {
            let names = keep(names, rows);
            let pieces = Pieces { size: new.len() as u64, parts: vec![(0, new.clone())] };
            check_written(pieces, &names, &Edits::new(), names.items.len())?;
        }

        // The record goes first: a pass that stops here has copied rows, and not yet lost any
        if !rows.is_empty() {
            self.write_record(object, &fetch, &withheld, rows, footprint, journal)?;
        }
        let stored = self.store.put(&object.key, new.clone(), Some(object), footprint)?;
        let end = new.slice(new.len().saturating_sub(usize::try_from(FOOTER)?)..);
        self.store.verify(&object.key, &stored, &end, footprint)?;
        Ok(stored)
    }

    /// Refuses the shard unless each row to withhold is still the one compared with the tests, it
    /// can lose rows and keep some, and the record of rows withheld before can take them.
    fn check_cut(
        &self,
        object: &Object,
        pieces: Pieces,
        old: &ArrowReaderMetadata,
        cut: &BTreeMap<usize, String>,
        footprint: &mut Footprint,
    ) -> Result<()> {
        let listed = cut.iter().map(|(&row, fingerprint)| (row, (None, fingerprint.as_str()))).collect();
        self.check_listed(object, pieces, old, &listed, footprint)?;
        check_cut(old, cut)?;
        let Some(record) = self.store.find(&record_key(&object.key, self.records)?)? else { return Ok(()) };
        let (_, record, _) = self.read_footer(&record, footprint)?;
        check_record(old.schema(), record.schema())
    }

    /// Adds the rows to those withheld from the shard before.
    fn write_record(
        &self,
        object: &Object,
        fetch: &dyn Fn(&Object, &str, &mut Footprint) -> Result<PathBuf>,
        withheld: &RecordBatch,
        rows: &BTreeMap<usize, String>,
        footprint: &mut Footprint,
        journal: &mut File,
    ) -> Result<()> {
        let record_key = record_key(&object.key, self.records)?;
        let known = self.store.find(&record_key)?;
        let known_path = known.as_ref().map(|known| fetch(known, "record.parquet", footprint)).transpose()?;
        let known_file = known_path
            .as_ref()
            .map(|path| anyhow::Ok((path.as_path(), bucket_or_folder_store::map(path)?)))
            .transpose()?;
        if let Some(record) = record(withheld, rows.values().cloned(), known_file)? {
            let stored = self.store.put(&record_key, record.clone(), known.as_ref(), footprint)?;
            self.store.verify(&record_key, &stored, &record, footprint)?;
            let total = Total { rows: rows.len(), withheld: rows.len(), ..Default::default() };
            write_journal(journal, &record_key, "withheld", &total, known.as_ref(), &stored)?;
        }
        Ok(())
    }
}

/// These columns of a whole row group.
fn read_group(pieces: &Pieces, old: &ArrowReaderMetadata, mask: &ProjectionMask, group: usize) -> Result<RecordBatch> {
    let reader = ParquetRecordBatchReaderBuilder::new_with_metadata(pieces.clone(), old.clone());
    let rows = usize::try_from(old.metadata().row_group(group).num_rows())?;
    let mut reader = reader.with_projection(mask.clone()).with_row_groups(vec![group]).with_batch_size(rows).build()?;
    let batch = reader.next().context("a row group is empty")??;
    ensure!(batch.num_rows() == rows, "a row group reads short");
    Ok(batch)
}

fn set_of(key: &str) -> String {
    key.split('/').take(3).collect::<Vec<_>>().join("/")
}

/// What the new captions change in each set, and how many captions of which translator make way.
fn print_additions(totals: &BTreeMap<(String, String), Total>, refused: &[Refused]) -> Result<()> {
    let mut sets = BTreeMap::<String, Counts>::new();
    for ((set, _), total) in totals {
        *sets.entry(set.clone()).or_default() += total.added;
    }
    for text in refused {
        let counts = sets.entry(set_of(&text.shard)).or_default();
        match text.reason {
            "script" => counts.refused_by_script += 1,
            _ => counts.refused_by_reference += 1,
        }
    }
    let mut all = Counts::default();
    sets.values().for_each(|counts| all += *counts);
    let sets = Vec::from_iter(sets.into_iter().chain([("all".into(), all)]));

    let mut table = Table::print([
        "set",
        "rows touched",
        "captions added",
        "of them in a new language",
        "shards that gain columns",
        "refused by script",
        "refused by reference",
    ])?;
    for (set, counts) in &sets {
        let Counts { rows, texts, new_languages, gained, refused_by_script, refused_by_reference, .. } = counts;
        table.row([set, rows, texts, new_languages, gained, refused_by_script, refused_by_reference])?;
    }
    if all.replaced == [0; TRANSLATORS.len()] {
        return Ok(());
    }
    let mut table = Table::print(["set", "translator", "captions replaced"])?;
    for (set, counts) in &sets {
        for ((_, translator), replaced) in TRANSLATORS.iter().zip(&counts.replaced).filter(|(_, count)| **count > 0) {
            table.row([set, translator, replaced])?;
        }
    }
    Ok(())
}

/// Replaces the shard with its named self, and keeps neither a journal nor the old footer.
fn name_shard(path: &Path, text: Option<String>, mode: Mode, footprint: &mut Footprint) -> Result<()> {
    let folder = path.parent().context("no folder")?;
    let scratch = tempfile::tempdir()?;
    let store = Store::Folder { input: folder.into(), output: folder.into() };
    let pass = Pass { text, ..Pass::without_changes(store, scratch.path().into(), mode) };
    let key = path.file_name().and_then(|name| name.to_str()).context("no name")?.to_string();
    let object = Object { key, size: path.metadata()?.len(), etag: String::new(), modified: None };
    let (kind, total) = pass.handle(&object, footprint, &mut open_lines(&scratch.path().join(JOURNAL))?)?;
    println!("{}: {} rows, {kind}", path.display(), total.rows);
    Ok(())
}

/// A row of a shard, which is named by its place in a list of shards.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct Place {
    shard: usize,
    row: usize,
}

/// A row that shows the item of an earlier one, which is kept.
struct RowCopy {
    place: Place,
    kept: Place,
    item: Uuid,
    /// Its fingerprint, once the kept row holds all that it has to give.
    ready: Option<String>,
}

/// Every row that shows an item of an earlier one, in the order of the shards and rows, from the
/// items of each shard.
fn find_copies(items: Vec<Vec<Uuid>>) -> Vec<RowCopy> {
    let mut places = Vec::with_capacity(items.iter().map(Vec::len).sum());
    for (shard, items) in items.into_iter().enumerate() {
        places.extend(items.into_iter().enumerate().map(|(row, item)| (item, Place { shard, row })));
    }
    places.sort_unstable();
    let mut copies = Vec::new();
    for places in places.chunk_by(|(one, _), (other, _)| one == other) {
        let (item, kept) = places[0];
        copies.extend(places[1..].iter().map(|&(_, place)| RowCopy { place, kept, item, ready: None }));
    }
    copies.sort_unstable_by_key(|copy| copy.place);
    copies
}

/// Columns of one text from people a row. What a copy says in one goes into the list that its name
/// and an `s` name, as `original_descriptions`, since a string has no room for it.
const SINGLE_TEXTS: [&str; 3] = ["caption", "original_description", "original_title"];

/// What becomes of the texts that a copy has in a column of lists.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Arrival {
    /// People wrote them, or the labels they come from, so each that the row lacks joins it.
    Joins,
    /// A model wrote them, so they go only to a row that has none.
    Fills,
    /// They are wrong on purpose, so they go to a row that has none, and only while no text that
    /// joined the row says the same.
    FillsWhileWrong,
}

impl Arrival {
    fn of(column: &str) -> Self {
        let is_label = ["captions", "grounding", "class_grounding"].contains(&column);
        let is_wrong = ["other_", "swapped_"].iter().any(|start| column.starts_with(start));
        match column {
            _ if is_label || column.starts_with("original_") => Self::Joins,
            _ if is_wrong || column.contains("anticaption") => Self::FillsWhileWrong,
            _ => Self::Fills,
        }
    }
}

/// The texts of one row, trimmed and in lower case, in one buffer.
#[derive(Default)]
struct HeldTexts {
    folded: String,
    ends: Vec<usize>,
}

impl HeldTexts {
    fn clear(&mut self) {
        self.folded.clear();
        self.ends.clear();
    }

    /// Adds the text, and tells whether none of those from the place `first` on says the same.
    fn add(&mut self, text: &str, first: usize) -> bool {
        let start = self.folded.len();
        self.folded.extend(text.trim().chars().flat_map(char::to_lowercase));
        let (held, folded) = self.folded.split_at(start);
        let start_of = |at: usize| if at == 0 { 0 } else { self.ends[at - 1] };
        let is_new = (first..self.ends.len()).all(|at| &held[start_of(at)..self.ends[at]] != folded);
        match is_new {
            true => self.ends.push(self.folded.len()),
            false => self.folded.truncate(start),
        }
        is_new
    }

    fn holds(&mut self, text: &str) -> bool {
        let (length, count) = (self.folded.len(), self.ends.len());
        let is_new = self.add(text, 0);
        self.folded.truncate(length);
        self.ends.truncate(count);
        !is_new
    }
}

/// The texts of one column of lists, in the shard of the rows that stay and in those of copies.
struct FoldedColumn<'a> {
    field: FieldRef,
    arrival: Arrival,
    /// The column and the one of single texts beside it, in the shard and then in each offer.
    texts: Vec<[Option<TextRows<'a>>; 2]>,
    /// The rows that change, and all that each holds then.
    rows: Vec<usize>,
    changed: ListBuilder<StringBuilder>,
}

impl<'a> FoldedColumn<'a> {
    /// The columns of texts that any of the shards has, those that others depend on first.
    fn each(shards: &[&'a RecordBatch]) -> Result<Vec<Self>> {
        let mut fields = BTreeMap::new();
        for field in shards.iter().rev().flat_map(|shard| shard.schema_ref().fields()) {
            if SINGLE_TEXTS.contains(&field.name().as_str()) {
                let field = list_field(&format!("{}s", field.name()));
                fields.entry(field.name().clone()).or_insert(Arc::new(field));
            } else if matches!(field.data_type(), DataType::List(element) if element.data_type() == &DataType::Utf8) {
                fields.insert(field.name().clone(), field.clone());
            }
        }
        let column = |(name, field): (String, FieldRef)| -> Result<Self> {
            let single = name.strip_suffix('s').filter(|single| SINGLE_TEXTS.contains(single));
            let texts_of = |shard: &&'a RecordBatch| -> Result<_> {
                let rows_of = |name| shard.column_by_name(name).map(TextRows::new).transpose();
                Ok([rows_of(&name)?, single.map_or(Ok(None), rows_of)?])
            };
            let DataType::List(element) = field.data_type() else { bail!("{name} is no list") };
            Ok(Self {
                arrival: Arrival::of(&name),
                texts: shards.iter().map(texts_of).collect::<Result<_>>()?,
                rows: Vec::new(),
                changed: ListBuilder::new(StringBuilder::new()).with_field(element.clone()),
                field,
            })
        };
        let mut columns = fields.into_iter().map(column).collect::<Result<Vec<_>>>()?;
        columns.sort_by_key(|column| column.arrival != Arrival::Joins);
        Ok(columns)
    }

    /// Whether the two come from one copy or from none: the texts of all translators, and their
    /// languages.
    fn goes_with(&self, other: &Self) -> bool {
        let is_translated = |column: &Self| {
            let translator = |(_, start): &(&str, &str)| column.field.name().starts_with(start);
            TRANSLATORS.iter().any(translator)
        };
        self.field.name() == other.field.name() || (is_translated(self) && is_translated(other))
    }

    fn row(&self, place: Place, texts: &mut Vec<&'a str>) {
        texts.clear();
        if let Some(rows) = &self.texts[place.shard][0] {
            rows.row(place.row, texts);
        }
    }

    fn is_empty(&self, place: Place) -> bool {
        self.texts[place.shard][0].as_ref().is_none_or(|rows| rows.places(place.row).1.is_empty())
    }
}

/// What `fold_row` reuses from row to row: the texts of a column, those of one copy, and all that
/// the row holds from people.
#[derive(Default)]
struct FoldScratch<'a> {
    texts: Vec<&'a str>,
    given: Vec<&'a str>,
    held: HeldTexts,
}

/// Puts into `scratch.texts` what the row holds in the column once each text that it lacks joined
/// it, and tells whether one did.
fn join_texts<'a>(
    column: &FoldedColumn<'a>,
    kept: Place,
    copies: impl Iterator<Item = Place>,
    scratch: &mut FoldScratch<'a>,
) -> bool {
    let FoldScratch { texts, given, held } = scratch;
    let first = held.ends.len();
    if let Some(single) = &column.texts[kept.shard][1] {
        single.row(kept.row, given);
        given.iter().for_each(|text| _ = held.add(text, first));
    }
    column.row(kept, texts);
    texts.iter().for_each(|text| _ = held.add(text, first));
    let old = texts.len();
    for copy in copies {
        for rows in column.texts[copy.shard].iter().flatten() {
            rows.row(copy.row, given);
            texts.extend(given.iter().filter(|text| !text.trim().is_empty() && held.add(text, first)));
        }
    }
    texts.len() > old
}

/// Puts into `scratch.texts` what the first of the row and its copies with any texts has in the
/// column, without the wrong ones that came true, and tells whether that changes the row.
fn fill_texts<'a>(
    columns: &[FoldedColumn<'a>],
    column: &FoldedColumn<'a>,
    kept: Place,
    copies: impl Iterator<Item = Place>,
    scratch: &mut FoldScratch<'a>,
) -> bool {
    let FoldScratch { texts, held, .. } = scratch;
    let has_texts = |place| columns.iter().any(|other| other.goes_with(column) && !other.is_empty(place));
    let from = std::iter::once(kept).chain(copies).find(|&place| has_texts(place)).unwrap_or(kept);
    column.row(from, texts);
    let mut is_other = from != kept;
    if column.arrival == Arrival::FillsWhileWrong {
        let is_read_by_place = column.field.name().contains("anticaption");
        for text in texts.iter_mut().filter(|text| !text.is_empty() && held.holds(text)) {
            *text = "";
            is_other = true;
        }
        texts.retain(|text| is_read_by_place || !text.is_empty());
    }
    is_other && !(texts.is_empty() && column.is_empty(kept))
}

/// Gives the row the texts of its copies, and tells whether that changes it.
fn fold_row<'a>(
    columns: &mut [FoldedColumn<'a>],
    kept: Place,
    copies: impl Iterator<Item = Place> + Clone,
    scratch: &mut FoldScratch<'a>,
) -> bool {
    let mut changes = false;
    scratch.held.clear();
    for at in 0..columns.len() {
        let gains = match columns[at].arrival {
            Arrival::Joins => join_texts(&columns[at], kept, copies.clone(), scratch),
            _ => fill_texts(columns, &columns[at], kept, copies.clone(), scratch),
        };
        if gains {
            columns[at].rows.push(kept.row);
            columns[at].changed.append_value(scratch.texts.iter().map(Some));
            changes = true;
        }
    }
    changes
}

/// The texts and the fingerprints of the rows of one shard that are copies.
struct Offer {
    texts: RecordBatch,
    fingerprints: Vec<String>,
}

/// A kept row, and where its copy is: the offer, and the row of it.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct Link {
    kept: Place,
    offer: usize,
    row: usize,
}

/// What the kept rows of one shard get from their copies.
struct Folded {
    /// The links whose kept rows hold already all that the copies have.
    ready: Vec<Link>,
    /// How many rows gain something in each column.
    gains: Vec<(String, usize)>,
}

/// Writes the columns that change, whole, as `--existing replace` has to have them, from the texts
/// that the shard has and the fingerprints of its rows.
fn write_folded(
    path: &Path,
    key: &str,
    texts: &RecordBatch,
    fingerprints: StringArray,
    columns: Vec<FoldedColumn>,
) -> Result<()> {
    let count = texts.num_rows();
    let shard = StringArray::from_iter_values(std::iter::repeat_n(key, count));
    let rows = Int64Array::from_iter_values(0..count as i64);
    let mut arrays: Vec<ArrayRef> = vec![Arc::new(shard), Arc::new(rows), Arc::new(fingerprints)];
    let named = NAMING.iter().zip(&arrays);
    let mut fields: Vec<_> =
        named.map(|(name, array)| Arc::new(Field::new(*name, array.data_type().clone(), false))).collect();
    for mut column in columns {
        let absent = absent(column.field.data_type(), 1);
        let (held, mut places): (_, Vec<_>) = match texts.column_by_name(column.field.name()) {
            Some(held) => (held, (0..count).map(|row| (0, row)).collect()),
            None => (&absent, vec![(0, 0); count]),
        };
        column.rows.iter().enumerate().for_each(|(at, &row)| places[row] = (1, at));
        arrays.push(interleave(&[held.as_ref(), &column.changed.finish()], &places)?);
        fields.push(column.field);
    }
    let list = RecordBatch::try_new(Arc::new(Schema::new(fields)), arrays)?;
    fs::create_dir_all(path.parent().context("no folder")?)?;
    let mut writer = parquet_and_tar_shards::writer(File::create(path)?, list.schema(), count)?;
    writer.write(&list)?;
    writer.close()?;
    Ok(())
}

impl Pass {
    /// How many rows the shard has, and their items, or none where its rows count one another.
    fn read_items(&self, object: &Object, footprint: &mut Footprint) -> Result<(usize, Vec<Uuid>)> {
        let (pieces, old, _) = self.read_footer(object, footprint)?;
        let rows = usize::try_from(old.metadata().file_metadata().num_rows())?;
        if ROW_NUMBERS.iter().any(|name| old.schema().column_with_name(name).is_some()) {
            return Ok((rows, Vec::new()));
        }
        ensure!(!target(&old)?.adds, "its rows have no names yet");
        let (pieces, mask) = self.read_with_names(object, pieces, &old, &[], footprint)?;
        let mut items = Vec::with_capacity(rows);
        for group in 0..old.metadata().num_row_groups() {
            items.extend(uuids(&read_group(&pieces, &old, &mask, group)?, NAME_COLUMNS[0]));
        }
        Ok((rows, items))
    }

    /// The shard with its printed columns read, and the lists of texts and single texts of rows.
    fn read_texts(
        &self,
        object: &Object,
        rows: Option<&[usize]>,
        footprint: &mut Footprint,
    ) -> Result<(ParquetRecordBatchReaderBuilder<Pieces>, RecordBatch)> {
        let (pieces, old, _) = self.read_footer(object, footprint)?;
        let printed = printed_columns(old.schema(), old.parquet_schema());
        let groups: Vec<_> = (0..old.metadata().num_row_groups()).collect();
        let pieces = self.read_columns(object, pieces, &old, &printed, &groups, footprint)?;
        let is_text = |field: &FieldRef| match field.data_type() {
            DataType::List(element) => element.data_type() == &DataType::Utf8,
            kind => kind == &DataType::Utf8 && SINGLE_TEXTS.contains(&field.name().as_str()),
        };
        let fields = old.schema().fields().iter().enumerate();
        let mask = fields.filter(|(_, field)| is_text(field)).map(|(at, _)| at);
        let mask = ProjectionMask::roots(old.parquet_schema(), mask);
        let total = usize::try_from(old.metadata().file_metadata().num_rows())?;
        let count = rows.map_or(total, <[usize]>::len);
        let mut reader = ParquetRecordBatchReaderBuilder::new_with_metadata(pieces.clone(), old.clone())
            .with_projection(mask)
            .with_batch_size(count);
        if let Some(rows) = rows {
            let rows = rows.iter().map(|&row| row..row + 1);
            reader = reader.with_row_selection(RowSelection::from_consecutive_ranges(rows, total));
        }
        let texts = reader.build()?.next().context("it has no rows")??;
        ensure!(texts.num_rows() == count, "it reads short");
        Ok((ParquetRecordBatchReaderBuilder::new_with_metadata(pieces, old), texts))
    }

    fn read_offer(&self, object: &Object, rows: &[usize], footprint: &mut Footprint) -> Result<Offer> {
        let (shard, texts) = self.read_texts(object, Some(rows), footprint)?;
        let mut names = fingerprint_rows_of(shard, rows)?;
        let fingerprints = rows.iter().map(|row| names.remove(row).unwrap().fingerprint).collect();
        Ok(Offer { texts, fingerprints })
    }

    /// Gives the kept rows of a shard the texts of their copies, and lists the columns that change.
    fn fold_shard(
        &self,
        object: &Object,
        links: &[Link],
        offers: &[Offer],
        footprint: &mut Footprint,
    ) -> Result<Folded> {
        let (shard, texts) = self.read_texts(object, None, footprint)?;
        // The shard stands first, and only the offers it is linked to follow
        let linked = Vec::from_iter(links.iter().map(|link| link.offer).collect::<BTreeSet<_>>());
        let shards: Vec<_> = std::iter::once(&texts).chain(linked.iter().map(|&offer| &offers[offer].texts)).collect();
        let mut columns = FoldedColumn::each(&shards)?;
        let mut scratch = FoldScratch::default();
        let mut ready = Vec::new();
        for links in links.chunk_by(|one, other| one.kept == other.kept) {
            let kept = Place { shard: 0, row: links[0].kept.row };
            let shard_of = |offer| linked.binary_search(&offer).unwrap() + 1;
            let copies = links.iter().map(|link| Place { shard: shard_of(link.offer), row: link.row });
            if !fold_row(&mut columns, kept, copies, &mut scratch) {
                ready.extend_from_slice(links);
            }
        }
        columns.retain(|column| !column.rows.is_empty());
        let gains = columns.iter().map(|column| (column.field.name().clone(), column.rows.len())).collect();
        if !columns.is_empty() {
            let rows: Vec<_> = (0..texts.num_rows()).collect();
            let names = fingerprint_rows_of(shard, &rows)?;
            let fingerprints = StringArray::from_iter_values(rows.iter().map(|row| &names[row].fingerprint));
            let path = self.state.join("columns").join(&object.key);
            write_folded(&path, &object.key, &texts, fingerprints, columns)?;
        }
        Ok(Folded { ready, gains })
    }
}

/// A release whose copies are listed, and the places of its shards in the list of all.
struct Release {
    set: String,
    shards: Range<usize>,
}

/// The releases given and the shards of all, whose order says which row of an item is kept. Each
/// set has one release here, or its rows would be copies of those of the other.
fn list_releases(store: &Store, prefixes: &[String]) -> Result<(Vec<Release>, Vec<Object>)> {
    let (mut releases, mut shards) = (Vec::<Release>::new(), Vec::new());
    for prefix in prefixes {
        let set = prefix.trim_end_matches('/');
        ensure!(set.split('/').count() == 2, "{prefix} is no release, as `vrsbench/v4` is");
        let name = |set: &str| set.split('/').next().map(String::from);
        ensure!(releases.iter().all(|other| name(&other.set) != name(set)), "{prefix} names its set a second time");
        let first = shards.len();
        let listed = store.list(&format!("{set}/train/"))?;
        shards.extend(listed.into_iter().filter(|object| can_enter_a_batch(&object.key)));
        releases.push(Release { set: set.into(), shards: first..shards.len() });
    }
    Ok((releases, shards))
}

/// A training shard, and how many rows it has.
struct Shard {
    object: Object,
    rows: usize,
}

impl Shard {
    /// Whether all its rows are copies to cut, given those that are copies.
    fn is_emptied(&self, copies: &[RowCopy]) -> bool {
        copies.len() == self.rows && copies.iter().all(|copy| copy.ready.is_some())
    }
}

/// The shards with their counts of rows, and the items of each.
fn read_items(
    pass: &Pass,
    objects: Vec<Object>,
    pool: &mut fu::ThreadPool,
    footprint: &mut Footprint,
) -> Result<(Vec<Shard>, Vec<Vec<Uuid>>)> {
    let read = map_in_pool(pool, objects.len(), footprint, |at, footprint| {
        pass.read_items(&objects[at], footprint).with_context(|| objects[at].key.clone())
    })?;
    Ok(objects.into_iter().zip(read).map(|(object, (rows, items))| (Shard { object, rows }, items)).unzip())
}

/// Gives the kept rows of one release the texts of their copies, which are held until it returns,
/// and says how many rows gain some in each column.
fn fold_texts(
    pass: &Pass,
    release: &Release,
    shards: &[Shard],
    copies: &mut [RowCopy],
    pool: &mut fu::ThreadPool,
    footprint: &mut Footprint,
) -> Result<BTreeMap<String, usize>> {
    let places: Vec<_> = (0..copies.len()).filter(|&at| release.shards.contains(&copies[at].kept.shard)).collect();
    let offered: Vec<_> =
        places.chunk_by(|&one, &other| copies[one].place.shard == copies[other].place.shard).collect();
    let mut offers = map_in_pool(pool, offered.len(), footprint, |at, footprint| {
        let object = &shards[copies[offered[at][0]].place.shard].object;
        let rows: Vec<_> = offered[at].iter().map(|&place| copies[place].place.row).collect();
        pass.read_offer(object, &rows, footprint).with_context(|| object.key.clone())
    })?;

    let mut links = Vec::with_capacity(places.len());
    for (offer, places) in offered.iter().enumerate() {
        let link = |(row, &place): (usize, &usize)| Link { kept: copies[place].kept, offer, row };
        links.extend(places.iter().enumerate().map(link));
    }
    links.sort_unstable();
    let links: Vec<_> = links.chunk_by(|one, other| one.kept.shard == other.kept.shard).collect();
    let folded = map_in_pool(pool, links.len(), footprint, |at, footprint| {
        let object = &shards[links[at][0].kept.shard].object;
        pass.fold_shard(object, links[at], &offers, footprint).with_context(|| object.key.clone())
    })?;

    let mut gains = BTreeMap::new();
    for folded in folded {
        folded.gains.into_iter().for_each(|(column, rows)| *gains.entry(column).or_insert(0) += rows);
        for Link { offer, row, .. } in folded.ready {
            copies[offered[offer][row]].ready = Some(std::mem::take(&mut offers[offer].fingerprints[row]));
        }
    }
    Ok(gains)
}

/// Lists the copies to cut, and the shards that hold nothing else.
fn write_lists(folder: &Path, shards: &[Shard], copies: &[RowCopy]) -> Result<()> {
    let mut cuts = Table::create(&folder.join("copies.tsv"), ["shard", "row", "row_sha256", "item", "kept_shard"])?;
    let mut emptied = Table::create(&folder.join("emptied.tsv"), ["shard", "rows"])?;
    for copies in copies.chunk_by(|one, other| one.place.shard == other.place.shard) {
        let shard = &shards[copies[0].place.shard];
        if shard.is_emptied(copies) {
            emptied.row([&shard.object.key, &shard.rows])?;
            continue;
        }
        for RowCopy { place, kept, item, ready } in copies {
            let Some(fingerprint) = ready else { continue };
            let kept_shard = &shards[kept.shard].object.key;
            cuts.row([&shard.object.key, &place.row, fingerprint, &hexadecimal(item), kept_shard])?;
        }
    }
    cuts.finish()?;
    emptied.finish()?;
    Ok(())
}

fn print_copies(releases: &[Release], shards: &[Shard], copies: &[RowCopy]) -> Result<()> {
    let mut table = Table::print([
        "set",
        "shards",
        "rows",
        "copies",
        "rows left",
        "copies ready to cut",
        "shards of copies alone",
    ])?;
    let first_of = |shard| copies.partition_point(|copy| copy.place.shard < shard);
    for Release { set, shards: places } in releases {
        let rows: usize = shards[places.clone()].iter().map(|shard| shard.rows).sum();
        let copies = &copies[first_of(places.start)..first_of(places.end)];
        let ready = copies.iter().filter(|copy| copy.ready.is_some()).count();
        let by_shard = copies.chunk_by(|one, other| one.place.shard == other.place.shard);
        let emptied = by_shard.filter(|copies| shards[copies[0].place.shard].is_emptied(copies)).count();
        table.row([set, &places.len(), &rows, &copies.len(), &(rows - copies.len()), &ready, &emptied])?;
    }
    Ok(())
}

fn list_copies(request: CopiesRequest, threads: Option<NonZeroUsize>, footprint: &mut Footprint) -> Result<()> {
    fs::create_dir(&request.lists).with_context(|| format!("{} has to be new", request.lists.display()))?;
    let mut pool = worker_pools_and_footprint::spawn(threads)?;
    let store = request.store.open()?.shared_by(pool.threads_count());
    let pass = Pass::without_changes(store, request.lists, Mode::Plan);
    let (releases, objects) = list_releases(&pass.store, &request.prefixes)?;
    let (shards, items) = read_items(&pass, objects, &mut pool, footprint)?;
    let mut copies = find_copies(items);
    let mut gains = Table::print(["set", "column", "rows that gain texts"])?;
    for release in &releases {
        for (column, rows) in fold_texts(&pass, release, &shards, &mut copies, &mut pool, footprint)? {
            gains.row([&release.set, &column, &rows])?;
        }
    }
    write_lists(&pass.state, &shards, &copies)?;
    print_copies(&releases, &shards, &copies)
}

fn main() -> Result<()> {
    let Arguments { verb, threads } = Arguments::parse();
    let mut footprint = Footprint::start();
    let done = match verb {
        Verb::Plan(request) => run(Mode::Plan, request, threads, &mut footprint),
        Verb::Write(request) => run(Mode::Write, request, threads, &mut footprint),
        Verb::ListCopies(request) => list_copies(request, threads, &mut footprint),
    };
    footprint.print()?;
    done
}

/// What a pass did with one shard: the kind of its rows, or why it was skipped, and the counts.
struct Outcome<'a> {
    key: &'a str,
    kind: String,
    total: Total,
}

fn print_edits(outcomes: &[Outcome]) -> Result<()> {
    let mut edited = outcomes.iter().filter(|outcome| outcome.total.has_edits()).peekable();
    if edited.peek().is_none() {
        return Ok(());
    }
    let mut table = Table::print([
        "shard",
        "rows edited",
        "captions removed",
        "texts read",
        "rows renamed",
        "captions added",
        "rows given columns",
    ])?;
    edited.try_for_each(|Outcome { key, total, .. }| {
        let Total { edited, captions, references, names, added, given, .. } = total;
        table.row([key, edited, captions, references, names, &added.texts, given])
    })
}

/// The counts of each set and kind, and of all.
fn print_totals(totals: &BTreeMap<(String, String), Total>, all: &Total) -> Result<()> {
    let mut table = Table::print(Total::COLUMNS)?;
    totals.iter().try_for_each(|(set_and_kind, total)| table.row(total.fields(set_and_kind)))?;
    table.row(all.fields(&("all".into(), String::new())))
}

fn run(mode: Mode, request: Request, threads: Option<NonZeroUsize>, footprint: &mut Footprint) -> Result<()> {
    let start = Instant::now();
    if let Some(shard) = &request.shard {
        return name_shard(shard, request.text, mode, footprint);
    }
    let state = request.state.as_deref().context("give a folder for the state")?;
    fs::create_dir_all(state)?;
    // Before the journal is read, as this cuts a line that a stopped run left unfinished
    let journal = open_lines(&state.join(JOURNAL))?;
    let mut pool = worker_pools_and_footprint::spawn(threads)?;
    let mut pass = Pass::open(mode, &request, state, pool.threads_count())?;
    let shards = pass.list_shards()?;
    pass.check_lists(&shards)?;

    pass.additions.retain(|key, _| is_covered(&pass.prefixes, key));
    let refused_texts = refuse(&mut pass.additions, &mut pool)?;
    if !request.new_captions.is_empty() {
        write_refused(&refused_texts, &state.join("refused.tsv"))?;
    }
    let has_columns = pass.prefixes.iter().any(|(_, columns)| !columns.is_empty());
    if has_columns {
        pass.renamed = pass.find_renamed(&shards, &mut pool, footprint)?;
    }
    let outcomes = map_in_pool(&mut pool, shards.len(), footprint, |at, footprint| {
        let key = &shards[at].key;
        // Opened to append, so the system keeps each line that a worker writes whole
        let done = pass.handle(&shards[at], footprint, &mut journal.try_clone()?);
        let done = done.inspect_err(|error| eprintln!("{key}: {error:#}"));
        Ok(done.ok().map(|(kind, total)| Outcome { key, kind, total }))
    })?;
    let outcomes: Vec<_> = outcomes.into_iter().flatten().collect();

    let (mut totals, mut all) = (BTreeMap::<_, Total>::new(), Total::default());
    for Outcome { key, kind, total } in &outcomes {
        *totals.entry((set_of(key), kind.clone())).or_default() += *total;
        all += *total;
    }
    print_edits(&outcomes)?;
    print_totals(&totals, &all)?;
    if !request.new_captions.is_empty() {
        print_additions(&totals, &refused_texts)?;
    }
    let (rate, refused) = (all.rows as f64 / start.elapsed().as_secs_f64(), shards.len() - outcomes.len());
    println!("{} rows, {rate:.0} rows a second, {refused} shards refused", all.rows);
    ensure!(refused == 0, "{refused} shards were refused");
    if has_columns && mode == Mode::Write {
        pass.store = pass.store.written();
        pass.check_renamed(&pass.list_shards()?, &mut pool, footprint)?;
    }
    Ok(())
}

/// The new texts of one row, by their languages, each with the place in `TRANSLATORS` of the
/// translator that wrote it.
#[derive(Default)]
struct Added {
    key: String,
    fingerprint: String,
    texts: BTreeMap<String, (usize, String)>,
}

/// The texts to add to each shard, by their rows.
type Additions = HashMap<String, BTreeMap<usize, Added>>;

/// A text that is not written, and why.
struct Refused {
    shard: String,
    row: usize,
    language: String,
    reason: &'static str,
    text: String,
}

#[derive(Clone, Copy, Default)]
struct Counts {
    rows: usize,
    texts: usize,
    /// Texts in a language that their row lacked.
    new_languages: usize,
    /// Captions that made way, by `TRANSLATORS`.
    replaced: [usize; TRANSLATORS.len()],
    /// Shards that had no columns of the translator.
    gained: usize,
    refused_by_script: usize,
    refused_by_reference: usize,
}

impl AddAssign for Counts {
    fn add_assign(&mut self, more: Self) {
        self.rows += more.rows;
        self.texts += more.texts;
        self.new_languages += more.new_languages;
        self.replaced.iter_mut().zip(more.replaced).for_each(|(count, more)| *count += more);
        self.gained += more.gained;
        self.refused_by_script += more.refused_by_script;
        self.refused_by_reference += more.refused_by_reference;
    }
}

/// The two columns of the translator at a place in `TRANSLATORS`: its texts and their languages.
fn translator_columns(translator: usize) -> [String; 2] {
    ["captions", "languages"].map(|kind| format!("{}_{kind}", TRANSLATORS[translator].1))
}

/// A list of texts, as every shard with translations has it.
fn list_field(name: &str) -> Field {
    Field::new_list(name, Field::new("element", DataType::Utf8, true), true)
}

fn read_additions(lists: &[PathBuf]) -> Result<Additions> {
    let mut additions = Additions::new();
    for list in lists {
        for batch in ParquetRecordBatchReaderBuilder::try_new(File::open(list)?)?.build()? {
            let batch = batch?;
            let column = |name: &str, kind: DataType| -> Result<ArrayRef> {
                let column = batch.column_by_name(name);
                let column = column.with_context(|| format!("{} has no column {name}", list.display()))?;
                ensure!(column.null_count() == 0, "{} has a row without {name}", list.display());
                Ok(cast(column, &kind)?)
            };
            let names = ["shard", "key", "row_sha256", "model", "language", "text"];
            let texts = names.iter().map(|name| column(name, DataType::Utf8)).collect::<Result<Vec<_>>>()?;
            let rows = column("row", DataType::Int64)?;
            for (at, &row) in rows.as_primitive::<Int64Type>().values().iter().enumerate() {
                let [shard, key, fingerprint, model, language, text] =
                    std::array::from_fn(|column| texts[column].as_string::<i32>().value(at));
                let translator = TRANSLATORS.iter().position(|(_, columns)| *columns == model);
                let translator = translator.with_context(|| format!("{} adds texts of {model}", list.display()))?;
                let row = usize::try_from(row).with_context(|| format!("{}: row {row}", list.display()))?;
                if !additions.contains_key(shard) {
                    additions.insert(shard.into(), BTreeMap::new());
                }
                let added = additions.get_mut(shard).unwrap().entry(row).or_default();
                if added.texts.is_empty() {
                    (added.key, added.fingerprint) = (key.into(), fingerprint.into());
                }
                let is_same = added.key == key && added.fingerprint == fingerprint;
                ensure!(is_same, "row {row} of {shard} has two keys or fingerprints");
                let old = added.texts.insert(language.into(), (translator, text.into()));
                ensure!(old.is_none(), "row {row} of {shard} has two texts in {language}");
            }
        }
    }
    Ok(additions)
}

/// The letters of each language's script, by the rule that the translations were made with.
struct Scripts {
    letters: Regex,
    kana: Regex,
    languages: HashMap<&'static str, Regex>,
}

impl Scripts {
    fn new() -> Self {
        let scripts = [
            ("kk ru uk", r"\p{Cyrillic}"),
            ("ar fa", r"\p{Arabic}\u{640}"),
            ("bn", r"\p{Bengali}"),
            ("el", r"\p{Greek}"),
            ("he", r"\p{Hebrew}"),
            ("hi", r"\p{Devanagari}"),
            ("hy", r"\p{Armenian}"),
            ("ja", r"\p{Han}\p{Hiragana}\p{Katakana}ー"),
            ("ka", r"\p{Georgian}"),
            ("ko", r"\p{Hangul}"),
            ("te", r"\p{Telugu}"),
            ("th", r"\p{Thai}"),
            ("zh", r"\p{Han}"),
            ("", r"\p{Latin}"),
        ];
        let compile = |(languages, script): (&'static str, &str)| {
            let letters = Regex::new(&format!(r"[{script}&&\p{{L}}]")).unwrap();
            languages.split(' ').map(move |language| (language, letters.clone()))
        };
        Self {
            letters: Regex::new(r"\p{L}").unwrap(),
            kana: Regex::new(r"[\p{Hiragana}\p{Katakana}ー&&\p{L}]").unwrap(),
            languages: scripts.into_iter().flat_map(compile).collect(),
        }
    }
}

/// Whether most letters of a text belong to the language's script, and none to a neighbour's
/// alphabet.
fn is_in_script(text: &str, language: &str, scripts: &Scripts) -> bool {
    let neighbours = match language {
        "uk" => "ыэъёЫЭЪЁ",
        "ru" => "іїєґІЇЄҐ",
        "ar" => "پچژ",
        _ => "",
    };
    let letters = scripts.letters.find_iter(text).count();
    if letters == 0 || text.contains(|letter| neighbours.contains(letter)) {
        return false;
    }
    let kazakh = |letter| "әғқңөұүһіӘҒҚҢӨҰҮҺІ".contains(letter);
    if language == "kk" && letters >= 20 && !text.contains(kazakh) {
        return false;
    }
    let kana = scripts.kana.is_match(text);
    if language == "zh" && kana || language == "ja" && letters >= 12 && !kana {
        return false;
    }
    let script = scripts.languages.get(language).unwrap_or(&scripts.languages[""]);
    2 * script.find_iter(text).count() >= letters
}

fn fault(text: &str, language: &str, scripts: &Scripts) -> Option<&'static str> {
    if !is_in_script(text, language, scripts) {
        return Some("script");
    }
    text_columns_and_folding::decode_nested_html_entities(text).map(|_| "reference")
}

/// Takes out the texts that cannot stand in a corpus, so that their rows keep what they have.
fn refuse(additions: &mut Additions, pool: &mut fu::ThreadPool) -> Result<Vec<Refused>> {
    if additions.is_empty() {
        return Ok(Vec::new());
    }
    let scripts = Scripts::new();
    let shards: Vec<(&String, &BTreeMap<usize, Added>)> = additions.iter().collect();
    let mut found: Vec<Vec<Refused>> = std::iter::repeat_with(Vec::new).take(pool.threads_count()).collect();
    let range = fu::ParallelRange::new(0..shards.len());
    fu::fold_with_scratch(pool, range, fu::DynamicScheduler, &mut found, |refused, at, _, _| {
        let (shard, rows) = shards[at];
        for (&row, added) in rows {
            for (language, (_, text)) in &added.texts {
                let Some(reason) = fault(text, language, &scripts) else { continue };
                let (shard, language, text) = (shard.clone(), language.clone(), text.clone());
                refused.push(Refused { shard, row, language, reason, text });
            }
        }
    })?;
    let mut refused: Vec<_> = found.into_iter().flatten().collect();
    for text in &refused {
        if let Some(added) = additions.get_mut(&text.shard).and_then(|rows| rows.get_mut(&text.row)) {
            added.texts.remove(&text.language);
        }
    }
    additions.values_mut().for_each(|rows| rows.retain(|_, added| !added.texts.is_empty()));
    additions.retain(|_, rows| !rows.is_empty());
    refused.sort_by(|one, other| (&one.shard, one.row, &one.language).cmp(&(&other.shard, other.row, &other.language)));
    Ok(refused)
}

fn write_refused(refused: &[Refused], path: &Path) -> Result<()> {
    let mut table = Table::create(path, ["shard", "row", "language", "reason", "text"])?;
    for Refused { shard, row, language, reason, text } in refused {
        table.row([shard, row, language, reason, text])?;
    }
    table.finish()?;
    Ok(())
}

/// The changed columns of the batch, whose first row is the shard's row `first`.
///
/// A new text goes into the columns of the translator that wrote it, and takes the place of every
/// translated text that its row has in its language, whichever translator wrote that. A batch
/// without the columns of a translator in `gains` gets them, with an empty list in each row that
/// gets no text. No other column is read or changed.
fn add_translations(
    batch: &RecordBatch,
    first: usize,
    added: &BTreeMap<usize, Added>,
    gains: [bool; TRANSLATORS.len()],
) -> Result<(RecordBatch, Counts)> {
    let mut counts = Counts::default();
    let wanted = |row: usize| added.get(&(first + row)).map(|added| &added.texts);
    for texts in (0..batch.num_rows()).filter_map(wanted) {
        counts.rows += 1;
        counts.texts += texts.len();
        counts.new_languages += texts.len();
    }
    // Languages that a row had, however many translators and captions it had them from
    let mut had = vec![Vec::new(); batch.num_rows()];
    let mut changed = Vec::new();
    for (order, (_, translator)) in TRANSLATORS.into_iter().enumerate() {
        let names = translator_columns(order);
        let lists: Vec<_> = names.iter().filter_map(|name| batch.column_by_name(name)).collect();
        ensure!(lists.len() != 1, "it has one of the columns {} and {}", names[0], names[1]);
        if lists.is_empty() && !gains[order] {
            continue;
        }
        let lists = lists.into_iter().zip(&names).map(|(list, name)| {
            let list = list.as_list_opt::<i32>().filter(|list| list.value_type() == DataType::Utf8);
            list.with_context(|| format!("its column {name} lists no text"))
        });
        let lists: Vec<&ListArray> = lists.collect::<Result<_>>()?;
        let fields = names
            .each_ref()
            .map(|name| batch.schema().field_with_name(name).cloned().unwrap_or_else(|_| list_field(name)));
        let mut new = fields.each_ref().map(|field| {
            let DataType::List(element) = field.data_type() else { unreachable!("checked above") };
            ListBuilder::new(StringBuilder::new()).with_field(element.clone())
        });
        let (mut replaced, mut written) = (0, 0);
        for (row, had) in had.iter_mut().enumerate() {
            let wanted = wanted(row);
            let values: Vec<ArrayRef> = lists.iter().map(|list| list.value(row)).collect();
            if let [texts, languages] = &values[..] {
                let (texts, languages): (&StringArray, &StringArray) = (texts.as_string(), languages.as_string());
                ensure!(
                    texts.len() == languages.len(),
                    "the {translator} captions of row {} do not match their languages",
                    first + row
                );
                for (text, language) in texts.iter().zip(languages) {
                    if let Some(language) = language.filter(|&name| wanted.is_some_and(|new| new.contains_key(name))) {
                        replaced += 1;
                        if !had.iter().any(|known| known == language) {
                            had.push(language.to_string());
                        }
                        continue;
                    }
                    new[0].values().append_option(text);
                    new[1].values().append_option(language);
                }
            }
            let written_before = written;
            for (language, (_, text)) in wanted.into_iter().flatten().filter(|(_, (writer, _))| *writer == order) {
                new[0].values().append_value(text);
                new[1].values().append_value(language);
                written += 1;
            }
            for (at, new) in new.iter_mut().enumerate() {
                new.append(written != written_before || lists.get(at).is_none_or(|list| list.is_valid(row)));
            }
        }
        counts.replaced[order] = replaced;
        if replaced == 0 && written == 0 && !gains[order] {
            continue;
        }
        for (field, mut new) in fields.into_iter().zip(new) {
            changed.push((field, Arc::new(new.finish()) as ArrayRef));
        }
    }
    counts.new_languages -= had.iter().map(Vec::len).sum::<usize>();
    let (fields, columns): (Vec<_>, _) = changed.into_iter().unzip();
    Ok((RecordBatch::try_new(Arc::new(Schema::new(fields)), columns)?, counts))
}

/// A shard's schema after the pass, in both of its forms.
struct Target {
    arrow: SchemaRef,
    parquet: SchemaDescPtr,
    /// Whether the shard gets the two columns, or has them already.
    adds: bool,
    renames: bool,
    /// Which of the old columns stay, by their places at the top level.
    kept: Vec<usize>,
}

fn uuid_type() -> DataType {
    DataType::FixedSizeBinary(16)
}

impl Target {
    /// The shard's own schema.
    fn same(old: &ArrowReaderMetadata) -> Self {
        let parquet = old.metadata().file_metadata().schema_descr_ptr();
        let kept = (0..old.schema().fields().len()).collect();
        Self { arrow: old.schema().clone(), parquet, adds: false, renames: false, kept }
    }
}

/// The schema that the shard gets, which is its own if it has both columns already.
fn target(old: &ArrowReaderMetadata) -> Result<Target> {
    let schema = old.schema();
    let kind = |name: &str| schema.column_with_name(name).map(|(_, field)| field.data_type());
    if NAME_COLUMNS.iter().all(|name| kind(name) == Some(&uuid_type())) {
        return Ok(Target::same(old));
    }
    let renames = matches!(kind(RENAMED.0), Some(DataType::Utf8 | DataType::LargeUtf8));
    for name in NAME_COLUMNS {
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
    fields.extend(NAME_COLUMNS.map(|name| Arc::new(Field::new(name, uuid_type(), false))));
    let mut metadata = schema.metadata().clone();
    metadata.remove(LISTED_COLUMNS);
    let arrow = Arc::new(Schema::new_with_metadata(fields, metadata));

    let converted = ArrowSchemaConverter::new().convert(&arrow)?;
    let root = old.parquet_schema().root_schema();
    let mut fields: Vec<_> = kept.iter().map(|&at| root.get_fields()[at].clone()).collect();
    for field in converted.root_schema().get_fields() {
        match fields.iter().position(|old| renames && field.name() == RENAMED.1 && old.name() == RENAMED.0) {
            Some(at) => fields[at] = field.clone(),
            None if NAME_COLUMNS.contains(&field.name()) => fields.push(field.clone()),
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
    Ok(Target { arrow, parquet, adds: true, renames, kept })
}

/// The shard's own schema, with these columns at its end.
fn target_with(old: &ArrowReaderMetadata, added: Vec<Field>) -> Result<Target> {
    let converted = ArrowSchemaConverter::new().convert(&Schema::new(added.clone()))?;
    let root = old.parquet_schema().root_schema();
    let fields = [root.get_fields(), converted.root_schema().get_fields()].concat();
    let root = Type::group_type_builder(root.name()).with_fields(fields).build()?;
    let fields: Vec<_> = old.schema().fields().iter().cloned().chain(added.into_iter().map(Arc::new)).collect();
    let arrow = Arc::new(Schema::new_with_metadata(fields, old.schema().metadata().clone()));
    Ok(Target { arrow, parquet: Arc::new(SchemaDescriptor::new(Arc::new(root))), ..Target::same(old) })
}

/// The places of the chunks that belong to the kept columns.
fn kept_leaves(schema: &SchemaDescriptor, kept: &[usize]) -> Vec<usize> {
    (0..schema.num_columns()).filter(|&leaf| kept.contains(&schema.get_column_root_idx(leaf))).collect()
}

/// The same chunk under another description, further into the file.
fn describe(chunk: &ColumnChunkMetaData, description: ColumnDescPtr, shift: i64) -> Result<ColumnChunkMetaData> {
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

fn arrays(names: &Names, rows: Range<usize>) -> Result<Vec<ArrayRef>> {
    let array = |uuids: &[Uuid]| anyhow::Ok(Arc::new(FixedSizeBinaryArray::try_from_iter(uuids.iter())?) as ArrayRef);
    Ok(vec![array(&names.items[rows.clone()])?, array(&names.sources[rows])?])
}

/// Hashes hold nothing to look up, so a dictionary or bounds would only add to them.
fn uuid_properties() -> Result<WriterProperties> {
    Ok(WriterProperties::builder()
        .set_compression(Compression::ZSTD(ZstdLevel::try_new(3)?))
        .set_dictionary_enabled(false)
        .set_statistics_enabled(EnabledStatistics::None)
        .set_offset_index_disabled(true)
        .set_max_row_group_row_count(None)
        .build())
}

/// The row ranges of the shard's row groups.
fn groups(metadata: &ParquetMetaData) -> Result<Vec<Range<usize>>> {
    let mut end = 0;
    let range = |group: &RowGroupMetaData| {
        let rows = usize::try_from(group.num_rows())?;
        end += rows;
        anyhow::Ok(end - rows..end)
    };
    metadata.row_groups().iter().map(range).collect()
}

/// Appends the pages of one row group's columns to the tail, and returns their chunks and how far
/// these moved.
fn append(
    batch: &RecordBatch,
    options: ArrowWriterOptions,
    tail: &mut Vec<u8>,
    body: u64,
) -> Result<(RowGroupMetaData, i64)> {
    let mut file = Vec::new();
    let mut writer = ArrowWriter::try_new_with_options(&mut file, batch.schema(), options)?;
    writer.write(batch)?;
    writer.flush()?;
    let pages = writer.bytes_written();
    let group = writer.close()?.row_group(0).clone();
    // The small file starts with four magic bytes, which are not carried over
    let shift = i64::try_from(body)? + i64::try_from(tail.len())? - 4;
    tail.extend_from_slice(&file[4..pages]);
    Ok((group, shift))
}

/// What follows the first `body` bytes of the old shard: the pages of the changed and the new
/// columns, and the new footer.
fn tail(old: &ParquetMetaData, target: &Target, names: &Names, edits: &Edits, body: u64) -> Result<Bytes> {
    let named = Arc::new(Schema::new(NAME_COLUMNS.map(|name| Field::new(name, uuid_type(), false)).to_vec()));
    let (root, descriptions) = (target.parquet.root_schema(), target.parquet.columns());
    let mut tail = Vec::new();
    let mut new_groups = Vec::with_capacity(old.num_row_groups());
    for (at, (old_group, rows)) in old.row_groups().iter().zip(groups(old)?).enumerate() {
        ensure!(!rows.is_empty(), "it has a row group without rows");
        let mut bytes = old_group.total_byte_size();
        let mut chunks: Vec<_> = old_group.columns().iter().map(|chunk| Some((chunk.clone(), 0))).collect();
        chunks.resize(descriptions.len(), None);
        let mut place = |roots: &[usize], added: RowGroupMetaData, shift: i64| {
            let leaves = roots.iter().flat_map(|&root_at| kept_leaves(&target.parquet, &[root_at]));
            for (leaf, chunk) in leaves.zip(added.columns()) {
                bytes += chunk.uncompressed_size();
                if let Some((replaced, _)) = chunks[leaf].replace((chunk.clone(), shift)) {
                    bytes -= replaced.uncompressed_size();
                }
            }
        };
        if let Some(changed) = edits.get(&at) {
            let schema = changed.schema();
            let roots = schema.fields().iter().map(|field| target.arrow.index_of(field.name()));
            let roots = roots.collect::<Result<Vec<_>, _>>()?;
            let fields = roots.iter().map(|&root_at| root.get_fields()[root_at].clone()).collect();
            let schema =
                SchemaDescriptor::new(Type::group_type_builder(root.name()).with_fields(fields).build()?.into());
            let options = ArrowWriterOptions::new()
                .with_properties(properties(old)?)
                .with_parquet_schema(schema)
                .with_schema_root(root.name().into());
            let (added, shift) = append(changed, options, &mut tail, body)?;
            place(&roots, added, shift);
        }
        if target.adds {
            let batch = RecordBatch::try_new(named.clone(), arrays(names, rows)?)?;
            let options = ArrowWriterOptions::new().with_properties(uuid_properties()?);
            let (added, shift) = append(&batch, options, &mut tail, body)?;
            let [item, source] = NAME_COLUMNS.map(|name| target.arrow.index_of(name));
            place(&[item?, source?], added, shift);
        }
        let chunks = chunks.into_iter().zip(descriptions).map(|(chunk, to)| {
            let (chunk, shift) = chunk.context("a column of the new footer has no chunk")?;
            describe(&chunk, to.clone(), shift)
        });
        let mut group = RowGroupMetaData::builder(target.parquet.clone())
            .set_num_rows(old_group.num_rows())
            .set_total_byte_size(bytes)
            .set_sorting_columns(old_group.sorting_columns().cloned())
            .set_column_metadata(chunks.collect::<Result<_>>()?);
        if let Some(at) = old_group.file_offset() {
            group = group.set_file_offset(at);
        }
        if let Some(ordinal) = old_group.ordinal() {
            group = group.set_ordinal(ordinal);
        }
        new_groups.push(group.build()?);
    }
    let file = old.file_metadata();
    let kept = file.key_value_metadata().into_iter().flatten().filter(|pair| pair.key != ARROW_SCHEMA_META_KEY);
    let mut pairs: Vec<_> = kept.filter(|pair| pair.key != LISTED_COLUMNS).cloned().collect();
    pairs.push(KeyValue::new(ARROW_SCHEMA_META_KEY.into(), encode_arrow_schema(&target.arrow)));
    let created_by = file.created_by().map(String::from);
    let file =
        FileMetaData::new(file.version(), file.num_rows(), created_by, Some(pairs), target.parquet.clone(), None);
    ParquetMetaDataWriter::new(&mut tail, &ParquetMetaData::new(file, new_groups)).finish()?;
    Ok(tail.into())
}

/// Reads the new columns back from a finished shard and compares them, before anything is replaced.
fn check_written(pieces: Pieces, names: &Names, edits: &Edits, rows: usize) -> Result<()> {
    let footer = ArrowReaderMetadata::load(&pieces, ArrowReaderOptions::new())?;
    let read = |columns: &[&str]| {
        let mask = ProjectionMask::columns(footer.parquet_schema(), columns.iter().copied());
        ParquetRecordBatchReaderBuilder::new_with_metadata(pieces.clone(), footer.clone()).with_projection(mask)
    };
    for (&group, changed) in edits {
        let schema = changed.schema();
        let columns: Vec<_> = schema.fields().iter().map(|field| field.name().as_str()).collect();
        let mut found = read(&columns).with_row_groups(vec![group]).with_batch_size(changed.num_rows()).build()?;
        let found = found.next().context("a row group is empty")??;
        let same = columns.iter().all(|name| found.column_by_name(name) == changed.column_by_name(name));
        ensure!(same, "the changed columns of row group {group} read differently from what was written");
    }
    let named = usize::try_from(footer.metadata().file_metadata().num_rows())?;
    ensure!(named == rows, "it has {named} rows, not {rows}");
    let mut at = 0;
    if names.items.is_empty() {
        return Ok(());
    }
    for batch in read(&NAME_COLUMNS).build()? {
        let batch = batch?;
        for (name, uuids) in NAME_COLUMNS.iter().zip([&names.items, &names.sources]) {
            let column = batch.column_by_name(name).unwrap().as_fixed_size_binary();
            let same = (0..batch.num_rows()).all(|row| column.value(row) == uuids[at + row]);
            ensure!(same, "the column {name} reads differently from what was written");
        }
        at += batch.num_rows();
    }
    ensure!(at == rows, "{at} rows read back, not {rows}");
    Ok(())
}

/// What one row loses.
#[derive(Default)]
struct ListedCaptions {
    fingerprint: String,
    captions: BTreeSet<Caption>,
}

#[derive(PartialEq, Eq, PartialOrd, Ord)]
struct Caption {
    /// The start of the names of both its columns, such as `translategemma27b`.
    model: String,
    language: String,
    text: String,
}

/// The captions to remove of each shard, by their rows.
type Captions = HashMap<String, BTreeMap<usize, ListedCaptions>>;
/// The changed columns of each row group that has some, with all of its rows.
type Edits = BTreeMap<usize, RecordBatch>;

fn read_captions(lists: &[PathBuf]) -> Result<Captions> {
    let mut captions = Captions::new();
    for list in lists {
        for line in read_list(list, ["shard", "row", "row_sha256", "model", "language", "text"])? {
            let [shard, row, fingerprint, model, language, text] = line;
            let place = format!("row {row} of {shard}");
            let row = row.parse().with_context(|| format!("{}: row {row:?}", list.display()))?;
            let listed = captions.entry(shard).or_default().entry(row).or_default();
            ensure!(listed.captions.is_empty() || listed.fingerprint == fingerprint, "{place} has two fingerprints");
            listed.fingerprint = fingerprint;
            ensure!(listed.captions.insert(Caption { model, language, text }), "{place} lists a caption twice");
        }
    }
    Ok(captions)
}

/// The list without the elements at these places, counted from its first one.
fn without(list: &ListArray, dropped: &BTreeSet<usize>) -> Result<ListArray> {
    let offsets = list.value_offsets();
    let first = usize::try_from(offsets[0])?;
    let count = usize::try_from(offsets[list.len()] - offsets[0])?;
    let kept: BooleanArray = (0..count).map(|at| Some(!dropped.contains(&at))).collect();
    let length = |ends: &[i32]| {
        let (start, end) = (usize::try_from(ends[0])? - first, usize::try_from(ends[1])? - first);
        anyhow::Ok(end - start - dropped.range(start..end).count())
    };
    let lengths = offsets.windows(2).map(length).collect::<Result<Vec<_>>>()?;
    let values = filter(&list.values().slice(first, count), &kept)?;
    let field = match list.data_type() {
        DataType::List(field) => field.clone(),
        kind => bail!("{kind} is no list"),
    };
    Ok(ListArray::try_new(field, OffsetBuffer::from_lengths(lengths), values, list.nulls().cloned())?)
}

/// The changed columns of the batch, whose first row is the shard's row `first`, without the listed
/// captions.
///
/// Refuses it unless each listed caption stands there once, and every caption has its language.
fn without_listed(batch: &RecordBatch, first: usize, listed: &BTreeMap<usize, ListedCaptions>) -> Result<RecordBatch> {
    let listed: Vec<_> = listed.range(first..first + batch.num_rows()).collect();
    let models: BTreeSet<_> =
        listed.iter().flat_map(|(_, row)| &row.captions).map(|caption| caption.model.as_str()).collect();
    let mut columns: Vec<(String, ArrayRef)> = Vec::new();
    for model in models {
        let names = ["captions", "languages"].map(|kind| format!("{model}_{kind}"));
        let find = |name: &String| -> Result<_> {
            let list = batch.column_by_name(name).and_then(|column| column.as_list_opt::<i32>());
            let list = list.with_context(|| format!("it has no lists {name}"))?;
            let texts = list.values().as_string_opt::<i32>();
            Ok((list, texts.with_context(|| format!("{name} lists no text"))?))
        };
        let ((captions, texts), (languages, codes)) = (find(&names[0])?, find(&names[1])?);
        let (text_offsets, code_offsets) = (captions.value_offsets(), languages.value_offsets());
        let row_of = |offsets: &[i32], row: usize| -> Result<Range<usize>> {
            Ok(usize::try_from(offsets[row])?..usize::try_from(offsets[row + 1])?)
        };
        for row in 0..batch.num_rows() {
            ensure!(
                row_of(text_offsets, row)?.len() == row_of(code_offsets, row)?.len(),
                "the {model} captions of row {} do not match their languages",
                first + row
            );
        }
        let mut dropped = BTreeSet::new();
        for (row, wanted) in &listed {
            let (texts_at, codes_at) = (row_of(text_offsets, *row - first)?, row_of(code_offsets, *row - first)?);
            for caption in wanted.captions.iter().filter(|caption| caption.model == model) {
                let places: Vec<_> = texts_at
                    .clone()
                    .zip(codes_at.clone())
                    .filter(|&(text, code)| texts.value(text) == caption.text && codes.value(code) == caption.language)
                    .collect();
                let [(place, _)] = places[..] else {
                    bail!("row {row} holds the listed {model} caption in {} {} times", caption.language, places.len());
                };
                dropped.insert(place - usize::try_from(text_offsets[0])?);
            }
        }
        for (name, list) in names.into_iter().zip([captions, languages]) {
            columns.push((name, Arc::new(without(list, &dropped)?)));
        }
    }
    let fields = columns.iter().map(|(name, _)| batch.schema().field_with_name(name).cloned());
    let schema = Schema::new(fields.collect::<Result<Vec<_>, _>>()?);
    Ok(RecordBatch::try_new(schema.into(), columns.into_iter().map(|(_, column)| column).collect())?)
}

/// The caption columns of a picture or a clip.
fn is_caption_column(field: &Field) -> bool {
    let is_named = ["caption", "grounding"].iter().any(|name| field.name().contains(name));
    is_named && matches!(field.data_type(), DataType::List(element) if element.data_type() == &DataType::Utf8)
}

/// The columns that hold character references, with those read, and how many texts had some.
fn read_references_of(batch: &RecordBatch) -> Result<(RecordBatch, usize)> {
    let (mut changed, mut columns) = (0, Vec::new());
    for (field, column) in batch.schema().fields().iter().zip(batch.columns()) {
        let list = column.as_list_opt::<i32>();
        let texts = list.map_or(column, |list| list.values()).as_string_opt::<i32>();
        let texts = texts.with_context(|| format!("its column {} holds no texts", field.name()))?;
        let before = changed;
        let mut read = |text| match text_columns_and_folding::decode_nested_html_entities(text) {
            Some(read) => {
                changed += 1;
                Cow::from(read)
            }
            None => Cow::from(text),
        };
        let mut column: ArrayRef = Arc::new(texts.iter().map(|text| text.map(&mut read)).collect::<StringArray>());
        if changed == before {
            continue;
        }
        if let (Some(list), DataType::List(element)) = (list, field.data_type()) {
            column =
                Arc::new(ListArray::try_new(element.clone(), list.offsets().clone(), column, list.nulls().cloned())?);
        }
        columns.push((field.clone(), column));
    }
    let (fields, columns): (Vec<_>, _) = columns.into_iter().unzip();
    let options = RecordBatchOptions::new().with_row_count(Some(batch.num_rows()));
    Ok((RecordBatch::try_new_with_options(Arc::new(Schema::new(fields)), columns, &options)?, changed))
}

/// The columns of both, and those of the second where both have one.
fn merge_columns(first: &RecordBatch, second: &RecordBatch) -> Result<RecordBatch> {
    let schema = first.schema();
    let is_kept = |field: &&FieldRef| second.column_by_name(field.name()).is_none();
    let kept = schema.fields().iter().filter(is_kept).map(|field| (field.clone(), first[field.name()].clone()));
    let schema = second.schema();
    let new = schema.fields().iter().cloned().zip(second.columns().iter().cloned());
    let (fields, columns): (Vec<_>, _) = kept.chain(new).unzip();
    Ok(RecordBatch::try_new(Arc::new(Schema::new(fields)), columns)?)
}

/// The batch with the changed columns in their old places.
fn replace_columns(batch: &RecordBatch, changed: &RecordBatch) -> Result<RecordBatch> {
    let schema = batch.schema();
    let columns = schema.fields().iter().zip(batch.columns());
    let columns = columns.map(|(field, old)| changed.column_by_name(field.name()).unwrap_or(old).clone());
    Ok(RecordBatch::try_new(schema.clone(), columns.collect())?)
}

/// What becomes of a listed column that a shard has already.
#[derive(Clone, Copy, Default, ValueEnum)]
enum Existing {
    /// The shard is refused.
    #[default]
    Refuse,
    /// The listed column is written in its place, as if the shard had none.
    Replace,
}

/// One list of new columns as it was read.
struct ColumnList {
    path: PathBuf,
    /// The fingerprint that each named row has to have.
    fingerprints: StringArray,
    values: RecordBatch,
    /// The place in the list of each row that it names, by shard.
    shards: HashMap<String, BTreeMap<usize, usize>>,
}

/// The lists of new columns, and what becomes of a column that a shard has already.
#[derive(Default)]
struct NewColumns {
    lists: Vec<ColumnList>,
    existing: Existing,
}

/// A column that the lists give to one shard.
struct GivenColumn<'a> {
    /// As the shard gets it.
    field: FieldRef,
    is_new: bool,
    values: &'a ArrayRef,
    /// What a row that the list does not name gets.
    absent: ArrayRef,
    places: &'a BTreeMap<usize, usize>,
}

/// The columns that the lists give to one shard, and the scratch that their row groups reuse.
struct Given<'a> {
    columns: Vec<GivenColumn<'a>>,
    indices: Vec<(usize, usize)>,
}

fn read_new_columns(paths: &[PathBuf], existing: Existing) -> Result<NewColumns> {
    let mut lists: Vec<ColumnList> = Vec::with_capacity(paths.len());
    for path in paths {
        let reader = ParquetRecordBatchReaderBuilder::try_new(File::open(path)?)?;
        let length = usize::try_from(reader.metadata().file_metadata().num_rows())?;
        let Some(batch) = reader.with_batch_size(length.max(1)).build()?.next().transpose()? else { continue };
        let column = |name: &str, kind: DataType| -> Result<ArrayRef> {
            let column = batch.column_by_name(name);
            let column = column.with_context(|| format!("{} has no column {name}", path.display()))?;
            ensure!(column.null_count() == 0, "{} has a row without {name}", path.display());
            Ok(cast(column, &kind)?)
        };
        let shards = column(NAMING[0], DataType::Utf8)?;
        let rows = column(NAMING[1], DataType::Int64)?;
        let fingerprints = column(NAMING[2], DataType::Utf8)?;
        let schema = batch.schema();
        let is_value = |at: &usize| !NAMING.contains(&schema.field(*at).name().as_str());
        let values = batch.project(&(0..schema.fields().len()).filter(is_value).collect::<Vec<_>>())?;
        ensure!(values.num_columns() > 0, "{} has no column to add", path.display());
        for field in values.schema_ref().fields() {
            let name = field.name();
            ensure!(!NAME_COLUMNS.contains(&name.as_str()), "{} gives {name}, which only names rows", path.display());
            for other in lists.iter().filter_map(|list| list.values.schema_ref().field_with_name(name).ok()) {
                let (kind, other) = (field.data_type(), other.data_type());
                ensure!(kind == other, "{} gives {name} as {kind}, and an earlier list as {other}", path.display());
            }
        }

        let mut named: HashMap<String, BTreeMap<usize, usize>> = HashMap::new();
        let shards = shards.as_string::<i32>();
        for (place, &row) in rows.as_primitive::<Int64Type>().values().iter().enumerate() {
            let shard = shards.value(place);
            let row = usize::try_from(row).with_context(|| format!("{}: row {row}", path.display()))?;
            if !named.contains_key(shard) {
                named.insert(shard.into(), BTreeMap::new());
            }
            let twice = named.get_mut(shard).unwrap().insert(row, place).is_some();
            ensure!(!twice, "{} lists row {row} of {shard} twice", path.display());
        }
        let fingerprints = fingerprints.as_string::<i32>().clone();
        lists.push(ColumnList { path: path.clone(), fingerprints, values, shards: named });
    }
    Ok(NewColumns { lists, existing })
}

/// What rows without a value get: an empty list in a column of lists, as the translators' columns
/// have, and a null in any other.
fn absent(kind: &DataType, rows: usize) -> ArrayRef {
    match kind {
        DataType::List(element) => Arc::new(ListArray::new(
            element.clone(),
            OffsetBuffer::new_zeroed(rows),
            new_empty_array(element.data_type()),
            None,
        )),
        DataType::LargeList(element) => Arc::new(LargeListArray::new(
            element.clone(),
            OffsetBuffer::new_zeroed(rows),
            new_empty_array(element.data_type()),
            None,
        )),
        kind => new_null_array(kind, rows),
    }
}

impl NewColumns {
    fn keys(&self) -> impl Iterator<Item = &String> {
        self.lists.iter().flat_map(|list| list.shards.keys())
    }

    fn names(&self, key: &str) -> bool {
        self.lists.iter().any(|list| list.shards.contains_key(key))
    }

    /// The fingerprint that each listed row of the shard has to have.
    fn fingerprints(&self, key: &str) -> Result<BTreeMap<usize, (Option<&str>, &str)>> {
        let mut rows = BTreeMap::new();
        for list in &self.lists {
            for (&row, &place) in list.shards.get(key).into_iter().flatten() {
                let fingerprint = list.fingerprints.value(place);
                let known = rows.insert(row, (None, fingerprint));
                ensure!(
                    known.is_none_or(|(_, known)| known == fingerprint),
                    "row {row} has two fingerprints in the lists"
                );
            }
        }
        Ok(rows)
    }

    /// The columns that the lists give to the shard of this schema. Refuses it where two lists give
    /// it one column, or where it has one already that is not to be replaced.
    fn given(&self, key: &str, schema: &Schema) -> Result<Given<'_>> {
        let mut columns: Vec<GivenColumn> = Vec::new();
        for list in &self.lists {
            let Some(places) = list.shards.get(key) else { continue };
            for (field, values) in list.values.schema_ref().fields().iter().zip(list.values.columns()) {
                let name = field.name();
                ensure!(columns.iter().all(|column| column.field.name() != name), "two lists give it {name}");
                let (field, is_new) = match (schema.field_with_name(name), self.existing) {
                    (Err(_), _) => (Arc::new(field.as_ref().clone().with_nullable(true)), true),
                    (Ok(_), Existing::Refuse) => {
                        bail!("it has a column {name} already, which `--existing replace` replaces")
                    }
                    (Ok(old), Existing::Replace) => {
                        let (kind, given) = (old.data_type(), field.data_type());
                        ensure!(
                            kind.equals_datatype(given),
                            "its column {name} is {kind}, and {} gives {given}",
                            list.path.display()
                        );
                        (Arc::new(old.clone()), false)
                    }
                };
                columns.push(GivenColumn { field, is_new, values, absent: absent(values.data_type(), 1), places });
            }
        }
        Ok(Given { columns, indices: Vec::new() })
    }
}

impl Given<'_> {
    /// The columns that the shard did not have.
    fn gained(&self) -> impl Iterator<Item = Field> {
        self.columns.iter().filter(|column| column.is_new).map(|column| column.field.as_ref().clone())
    }

    /// The given columns of the row group with the shard's rows `rows`.
    fn write(&mut self, rows: Range<usize>) -> Result<RecordBatch> {
        let mut arrays = Vec::with_capacity(self.columns.len());
        for column in &self.columns {
            self.indices.clear();
            self.indices.resize(rows.len(), (0, 0));
            for (&row, &place) in column.places.range(rows.clone()) {
                self.indices[row - rows.start] = (1, place);
            }
            let array = interleave(&[column.absent.as_ref(), column.values.as_ref()], &self.indices)?;
            let kind = column.field.data_type();
            arrays.push(if array.data_type() == kind { array } else { cast(&array, kind)? });
        }
        let fields: Fields = self.columns.iter().map(|column| column.field.clone()).collect();
        Ok(RecordBatch::try_new(Arc::new(Schema::new(fields)), arrays)?)
    }
}

/// The new name of every text that changes, by its old one.
type Renamed = HashMap<Uuid, Uuid>;

/// What the texts of one shard say before anything is written.
struct Found {
    key: String,
    /// The column read whose texts name the rows, or none where something else does.
    named_by: Option<String>,
    items: Vec<Uuid>,
    /// The sources that are not their row's own item.
    pointers: Vec<Uuid>,
    renamed: Renamed,
}

/// The dataset and the version, such as `mmarco/v2/`.
fn release(key: &str) -> &str {
    key.match_indices('/').nth(1).map_or(key, |(at, _)| &key[..=at])
}

fn uuids(batch: &RecordBatch, name: &str) -> Vec<Uuid> {
    batch[name].as_fixed_size_binary().iter().map(|uuid| uuid.unwrap().try_into().unwrap()).collect()
}

fn hexadecimal(uuid: &Uuid) -> impl Display + use<> {
    let mut digits = [0; 32];
    parquet_and_tar_shards::write_hex(uuid, &mut digits);
    fmt::from_fn(move |output| digits.iter().try_for_each(|&digit| output.write_char(digit.into())))
}

fn read_renamed(path: &Path) -> Result<Renamed> {
    let text = if path.exists() { fs::read_to_string(path)? } else { String::new() };
    let line = |line: &str| {
        let pair = line.split_once('\t').filter(|(_, new)| !new.contains('\t'));
        let (old, new) = pair.with_context(|| {
            format!("{}: {line:?} is no old and new name; give each verb its own state folder", path.display())
        })?;
        Ok((read_hex(old)?, read_hex(new)?))
    };
    text.lines().map(line).collect()
}

/// Keeps the names that changed for a later run, sorted by the old ones.
fn write_renamed(renamed: &Renamed, path: &Path) -> Result<()> {
    let mut names: Vec<_> = renamed.iter().collect();
    names.sort_unstable();
    let mut table = Table::headless(Vec::new());
    names.into_iter().try_for_each(|(old, new)| table.row([&hexadecimal(old), &hexadecimal(new)]))?;
    write_whole(path, &table.finish()?)
}

/// Refuses the shards of a release if a name would change in a column that is not read, or a row
/// would point at an item that none of them has.
fn check_pointers(found: &[&Found], renamed: &Renamed) -> Result<()> {
    let new_name = |uuid: &Uuid| *renamed.get(uuid).unwrap_or(uuid);
    let (named, others): (Vec<&Found>, Vec<&Found>) = found.iter().partition(|found| found.named_by.is_some());
    for Found { key, items, .. } in others {
        let is_kept = items.iter().all(|item| !renamed.contains_key(item));
        ensure!(is_kept, "{key}: a text that names a row is in a column that is not read");
    }
    let items: HashSet<_> = named.iter().flat_map(|found| &found.items).map(new_name).collect();
    for Found { key, pointers, .. } in named {
        let lost = pointers.iter().find(|source| !items.contains(&new_name(source)));
        ensure!(lost.is_none(), "{key}: the source {} is no item of these shards", hexadecimal(lost.unwrap()));
    }
    Ok(())
}

impl Pass {
    /// The columns to read that were given with the shard's prefix.
    fn given_columns(&self, key: &str) -> Option<&[String]> {
        let is_given = |(prefix, columns): &&(String, Vec<String>)| !columns.is_empty() && key.starts_with(prefix);
        self.prefixes.iter().find(is_given).map(|(_, columns)| columns.as_slice())
    }

    /// The mask of these columns and of both names, and the row groups' pieces under it.
    fn read_with_names(
        &self,
        object: &Object,
        pieces: Pieces,
        old: &ArrowReaderMetadata,
        columns: &[String],
        footprint: &mut Footprint,
    ) -> Result<(Pieces, ProjectionMask)> {
        let names = columns.iter().map(String::as_str).chain(NAME_COLUMNS);
        let roots = names.map(|name| old.schema().index_of(name)).collect::<Result<Vec<_>, _>>()?;
        let mask = ProjectionMask::roots(old.parquet_schema(), roots);
        let groups: Vec<_> = (0..old.metadata().num_row_groups()).collect();
        Ok((self.read_columns(object, pieces, old, &mask, &groups, footprint)?, mask))
    }

    fn find_in(&self, object: &Object, columns: &[String], footprint: &mut Footprint) -> Result<Found> {
        let (pieces, old, _) = self.read_footer(object, footprint)?;
        ensure!(!target(&old)?.adds, "its rows have to be named first");
        let (pieces, mask) = self.read_with_names(object, pieces, &old, columns, footprint)?;
        let (mut items, mut pointers, mut renamed) = (Vec::new(), Vec::new(), Renamed::new());
        let mut matches = vec![0; columns.len()];
        let (mut old_names, mut new_names) = (Vec::new(), Vec::new());
        for group in 0..old.metadata().num_row_groups() {
            let batch = read_group(&pieces, &old, &mask, group)?;
            let (group_items, sources) = (uuids(&batch, NAME_COLUMNS[0]), uuids(&batch, NAME_COLUMNS[1]));
            for (name, matches) in columns.iter().zip(&mut matches) {
                let column = &batch[name.as_str()];
                // A text that may be missing names nothing
                if column.null_count() > 0 {
                    continue;
                }
                let texts = RecordBatch::try_from_iter([(name, column.clone())])?;
                let (read, _) = read_references_of(&texts)?;
                old_names.clear();
                new_names.clear();
                name_texts(column, &mut old_names)?;
                name_texts(read.column_by_name(name).unwrap_or(column), &mut new_names)?;
                for ((old_name, new_name), item) in old_names.iter().zip(&new_names).zip(&group_items) {
                    *matches += usize::from(old_name == item);
                    if old_name == item && new_name != old_name {
                        renamed.insert(*old_name, *new_name);
                    }
                }
            }
            pointers
                .extend(sources.iter().zip(&group_items).filter(|(source, item)| source != item).map(|(uuid, _)| uuid));
            items.extend(group_items);
        }
        let (&most, name) = matches.iter().zip(columns).max_by_key(|(matches, _)| **matches).context("no columns")?;
        ensure!(most == 0 || most == items.len(), "{} rows are not named by their {name}", items.len() - most);
        let named_by = (most > 0).then(|| name.clone());
        // Without such a column a source is no text's name, as an article's is not
        if named_by.is_none() {
            pointers.clear();
        }
        Ok(Found { key: object.key.clone(), named_by, items, pointers, renamed })
    }

    /// Refuses a run that leaves out a shard of a release it reads, as its rows may point at the
    /// others.
    fn check_whole(&self, shards: &[Object]) -> Result<()> {
        let given = shards.iter().filter(|object| self.given_columns(&object.key).is_some());
        for release in given.map(|object| release(&object.key)).collect::<BTreeSet<_>>() {
            let objects = self.store.list(release)?;
            let mut keys = objects.iter().map(|object| &object.key).filter(|key| can_enter_a_batch(key));
            let left = keys.find(|key| self.given_columns(key).is_none());
            ensure!(left.is_none(), "{} is left out: give {release} whole, with its columns", left.unwrap());
        }
        Ok(())
    }

    /// Reads the shards that have columns given, saves which names change, and refuses them all if
    /// a row would point at nothing.
    fn find_renamed(&self, shards: &[Object], pool: &mut fu::ThreadPool, footprint: &mut Footprint) -> Result<Renamed> {
        self.check_whole(shards)?;
        let path = self.state.join("renamed.tsv");
        let mut renamed = read_renamed(&path)?;
        let given: Vec<_> =
            shards.iter().filter_map(|object| Some((object, self.given_columns(&object.key)?))).collect();
        let found = map_in_pool(pool, given.len(), footprint, |at, footprint| {
            let (object, columns) = given[at];
            self.find_in(object, columns, footprint).with_context(|| object.key.clone())
        })?;
        found.iter().for_each(|found| renamed.extend(&found.renamed));

        let mut releases: BTreeMap<_, Vec<_>> = BTreeMap::new();
        for found in &found {
            releases.entry(release(&found.key)).or_default().push(found);
        }
        self.print_renamed(&releases)?;
        releases.values().try_for_each(|found| check_pointers(found, &renamed))?;
        if self.mode == Mode::Write {
            write_renamed(&renamed, &path)?;
        }
        Ok(renamed)
    }

    fn print_renamed(&self, releases: &BTreeMap<&str, Vec<&Found>>) -> Result<()> {
        let mut table = Table::print(["release", "columns read", "item made from", "names changed"])?;
        for (release, found) in releases {
            let columns: BTreeSet<_> =
                found.iter().filter_map(|found| self.given_columns(&found.key)).flatten().map(String::as_str).collect();
            let named_by: BTreeSet<_> =
                found.iter().map(|found| found.named_by.as_deref().unwrap_or("no column read")).collect();
            let changed: HashSet<_> = found.iter().flat_map(|found| found.renamed.keys()).collect();
            let list = |names: BTreeSet<&str>| Vec::from_iter(names).join(", ");
            table.row([release, &list(columns), &list(named_by), &changed.len()])?;
        }
        Ok(())
    }

    /// Replaces the names that changed in both columns, and returns how many rows had some.
    fn rename(
        &self,
        object: &Object,
        pieces: Pieces,
        old: &ArrowReaderMetadata,
        cut: Option<&BTreeMap<usize, String>>,
        edits: &mut Edits,
        footprint: &mut Footprint,
    ) -> Result<usize> {
        if self.renamed.is_empty() || self.given_columns(&object.key).is_none() {
            return Ok(0);
        }
        let (pieces, mask) = self.read_with_names(object, pieces, old, &[], footprint)?;
        let mut count = 0;
        for (group, rows) in groups(old.metadata())?.into_iter().enumerate() {
            let batch = read_group(&pieces, old, &mask, group)?;
            let schema = batch.schema();
            let names: Vec<_> = schema.fields().iter().map(|field| uuids(&batch, field.name())).collect();
            let is_renamed = |row: usize| names.iter().any(|uuids| self.renamed.contains_key(&uuids[row]));
            let is_kept = |row: usize| !cut.is_some_and(|cut| cut.contains_key(&(rows.start + row)));
            let renamed: Vec<_> = (0..rows.len()).filter(|&row| is_renamed(row)).collect();
            if renamed.is_empty() {
                continue;
            }
            count += renamed.into_iter().filter(|&row| is_kept(row)).count();
            let new_column = |uuids: &Vec<Uuid>| -> Result<ArrayRef> {
                let uuids = uuids.iter().map(|uuid| self.renamed.get(uuid).unwrap_or(uuid));
                Ok(Arc::new(FixedSizeBinaryArray::try_from_iter(uuids)?))
            };
            let new = RecordBatch::try_new(schema, names.iter().map(new_column).collect::<Result<_>>()?)?;
            let edit = edits.get(&group).map_or(Ok(new.clone()), |changed| merge_columns(changed, &new))?;
            edits.insert(group, edit);
        }
        Ok(count)
    }

    /// Reads both names back, and fails if an old one is left.
    fn check_renamed(&self, shards: &[Object], pool: &mut fu::ThreadPool, footprint: &mut Footprint) -> Result<()> {
        let new: HashSet<_> = self.renamed.values().collect();
        let is_retired = |uuid: &Uuid| self.renamed.contains_key(uuid) && !new.contains(uuid);
        let given: Vec<_> = shards.iter().filter(|object| self.given_columns(&object.key).is_some()).collect();
        map_in_pool(pool, given.len(), footprint, |at, footprint| {
            let (pieces, old, _) = self.read_footer(given[at], footprint)?;
            let (pieces, mask) = self.read_with_names(given[at], pieces, &old, &[], footprint)?;
            for group in 0..old.metadata().num_row_groups() {
                let batch = read_group(&pieces, &old, &mask, group)?;
                for name in NAME_COLUMNS {
                    let left = uuids(&batch, name).into_iter().find(|uuid| is_retired(uuid));
                    ensure!(left.is_none(), "{}: its {name} still has {}", given[at].key, hexadecimal(&left.unwrap()));
                }
            }
            Ok(())
        })?;
        Ok(())
    }
}

/// The rows to withhold of each shard, with their fingerprints.
type Cuts = HashMap<String, BTreeMap<usize, String>>;

/// The named columns of a tab-separated list with a header.
fn read_list<const COUNT: usize>(list: &Path, names: [&str; COUNT]) -> Result<Vec<[String; COUNT]>> {
    let mut reader = csv::ReaderBuilder::new().delimiter(b'\t').from_path(list)?;
    let header = reader.headers()?.clone();
    let mut places = [0; COUNT];
    for (place, name) in places.iter_mut().zip(names) {
        let column = header.iter().position(|column| column == name);
        *place = column.with_context(|| format!("{} has no column {name}", list.display()))?;
    }
    reader.records().map(|line| Ok(line.map(|line| places.map(|place| line[place].into()))?)).collect()
}

fn read_cuts(lists: &[PathBuf]) -> Result<Cuts> {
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
fn record_key(key: &str, records: &str) -> Result<String> {
    let mut parts = key.split('/');
    let (Some(dataset), Some(release), Some("train"), Some(file), None) =
        (parts.next(), parts.next(), parts.next(), parts.next(), parts.next())
    else {
        bail!("only training shards lose rows")
    };
    Ok(format!("{dataset}/{release}/{records}{file}"))
}

fn properties(old: &ParquetMetaData) -> Result<WriterProperties> {
    let first = old.row_group(0);
    let compression = Compression::ZSTD(ZstdLevel::try_new(3)?);
    let bytes: i64 = old.row_groups().iter().map(|group| group.total_byte_size()).sum();
    let row_bytes = usize::try_from(bytes / old.file_metadata().num_rows().max(1))?;
    let mut properties = WriterProperties::builder()
        .set_compression(compression)
        .set_statistics_enabled(EnabledStatistics::Chunk)
        .set_offset_index_disabled(true)
        .set_max_row_group_row_count(None)
        // Pages are cut between such batches, and a thousand films would make a page of a gigabyte
        .set_write_batch_size((1usize << 20).checked_div(row_bytes).unwrap_or(1024).clamp(1, 1024));
    for chunk in first.columns() {
        let path = chunk.column_path().clone();
        properties = properties.set_column_dictionary_enabled(path.clone(), chunk.dictionary_page_offset().is_some());
        if chunk.compression() == Compression::UNCOMPRESSED {
            properties = properties.set_column_compression(path, Compression::UNCOMPRESSED);
        }
    }
    for name in NAME_COLUMNS {
        let path = ColumnPath::from(name);
        properties = properties
            .set_column_dictionary_enabled(path.clone(), false)
            .set_column_statistics_enabled(path, EnabledStatistics::None);
    }
    Ok(properties.build())
}

/// Refuses to cut a shard with a column that counts its rows, or one that would keep none.
fn check_cut(old: &ArrowReaderMetadata, rows: &BTreeMap<usize, String>) -> Result<()> {
    for name in ROW_NUMBERS {
        ensure!(old.schema().column_with_name(name).is_none(), "its column {name} counts rows");
    }
    let total = usize::try_from(old.metadata().file_metadata().num_rows())?;
    ensure!(rows.len() < total, "every one of its rows is listed");
    Ok(())
}

struct Cut<'a> {
    /// The whole old shard.
    bytes: Bytes,
    old: &'a ArrowReaderMetadata,
    rows: &'a BTreeMap<usize, String>,
    edits: &'a Edits,
}

impl Cut<'_> {
    fn read_group(&self, group: usize) -> Result<RecordBatch> {
        let reader = ParquetRecordBatchReaderBuilder::new_with_metadata(self.bytes.clone(), self.old.clone());
        let rows = usize::try_from(self.old.metadata().row_group(group).num_rows())?;
        let mut reader = reader.with_row_groups(vec![group]).with_batch_size(rows).build()?;
        let batch = reader.next().context("a row group is empty")??;
        ensure!(batch.num_rows() == rows, "a row group reads short");
        Ok(batch)
    }

    /// Writes the shard without the rows, and returns them as they stood. Row groups that change
    /// nothing keep their bytes.
    fn write(&self, target: &Target, names: &Names, output: File) -> Result<RecordBatch> {
        let old = self.old.metadata();
        let (arrow, parquet) = (&target.arrow, &target.parquet);
        let kept_leaves = kept_leaves(old.file_metadata().schema_descr(), &target.kept);
        let options = ArrowWriterOptions::new()
            .with_properties(properties(old)?)
            .with_parquet_schema(parquet.as_ref().clone())
            .with_schema_root(parquet.root_schema().name().into());
        let writer = ArrowWriter::try_new_with_options(output, arrow.clone(), options)?;
        let (mut file, writers): (_, ArrowRowGroupWriterFactory) = writer.into_serialized_writer()?;
        let mut withheld = Vec::new();
        for (group, rows) in groups(old)?.into_iter().enumerate() {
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
                        bytes_written: u64::try_from(chunk.compressed_size())?,
                        rows_written: rows.len() as u64,
                        metadata: describe(chunk, parquet.column(at), 0)?,
                        bloom_filter: None,
                        column_index: None,
                        offset_index: None,
                    };
                    out.append_column(&self.bytes, close)?;
                }
                leaves.by_ref().take(kept_leaves.len()).for_each(drop);
            } else {
                let batch = self.read_group(group)?;
                let at = cut.iter().map(|&row| u32::try_from(row)).collect::<Result<Vec<_>, _>>()?;
                withheld.push(take_record_batch(&batch, &UInt32Array::from(at))?);
                let batch = edit.map_or(Ok(batch.clone()), |changed| replace_columns(&batch, changed))?;
                columns.extend(batch.project(&target.kept)?.columns().to_vec());
            }
            if target.adds {
                columns.extend(arrays(names, rows.clone())?);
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
        let left = usize::try_from(old.file_metadata().num_rows())? - self.rows.len();
        ensure!(
            usize::try_from(metadata.file_metadata().num_rows())? == left,
            "the shard holds another number of rows"
        );
        Ok(concat_batches(self.old.schema(), &withheld)?)
    }
}

/// The names of the rows that stay.
fn keep(names: Names, cut: &BTreeMap<usize, String>) -> Names {
    let kept = |uuids: Vec<_>| {
        uuids.into_iter().enumerate().filter(|(row, _)| !cut.contains_key(row)).map(|(_, uuid)| uuid).collect()
    };
    Names { items: kept(names.items), sources: kept(names.sources) }
}

/// The columns of withheld rows as they stood before they had names, since those kept earlier have
/// none: their places among the shard's, and their schema.
fn unnamed(shard: &Schema) -> (Vec<usize>, SchemaRef) {
    let is_named = |field: &FieldRef| {
        NAME_COLUMNS.contains(&field.name().as_str()) && field.data_type() == &DataType::FixedSizeBinary(16)
    };
    let kept: Vec<_> = (0..shard.fields().len()).filter(|&at| !is_named(&shard.fields()[at])).collect();
    let renames = kept.len() < shard.fields().len() && shard.column_with_name(RENAMED.1).is_some();
    let back = |&at: &usize| {
        let field = &shard.fields()[at];
        match renames && field.name() == RENAMED.1 {
            true => Arc::new(field.as_ref().clone().with_name(RENAMED.0)),
            false => field.clone(),
        }
    };
    let fields: Fields = kept.iter().map(back).collect();
    (kept, Arc::new(Schema::new_with_metadata(fields, shard.metadata().clone())))
}

/// Refuses a record of rows withheld from the shard that has a column their rows lack, or that
/// holds one as another type. A column that the shard gained after the record was written is fine.
fn check_record(shard: &Schema, record: &Schema) -> Result<()> {
    let (_, rows) = unnamed(shard);
    for field in record.fields() {
        let name = field.name();
        let column = rows.field_with_name(name);
        let column = column.ok().with_context(|| format!("its withheld rows have a column {name} that it has not"))?;
        let (kind, held) = (column.data_type(), field.data_type());
        ensure!(kind.equals_datatype(held), "its withheld rows hold {name} as {held}, and it as {kind}");
    }
    Ok(())
}

/// The record of withheld rows with these added, or nothing if it holds them all.
///
/// A pass that stopped between the record and the shard finds its rows here again, by their
/// fingerprints.
fn record(
    withheld: &RecordBatch,
    fingerprints: impl Iterator<Item = String>,
    old: Option<(&Path, Bytes)>,
) -> Result<Option<Bytes>> {
    let (kept, schema) = unnamed(withheld.schema_ref());
    let mut new = RecordBatch::try_new(schema.clone(), kept.iter().map(|&at| withheld.column(at).clone()).collect())?;
    let mut batches = Vec::new();
    if let Some((path, bytes)) = old {
        let footer = ArrowReaderMetadata::load(&bytes, ArrowReaderOptions::new())?;
        check_record(withheld.schema_ref(), footer.schema())?;
        let rows: Vec<_> = (0..usize::try_from(footer.metadata().file_metadata().num_rows())?).collect();
        let known: HashSet<_> = row_keys_and_fingerprints::fingerprint_rows(path, &rows)?
            .into_values()
            .map(|name| name.fingerprint)
            .collect();
        let is_new: BooleanArray = fingerprints.map(|name| Some(!known.contains(&name))).collect();
        new = filter_record_batch(&new, &is_new)?;
        if new.num_rows() == 0 {
            return Ok(None);
        }
        for batch in ParquetRecordBatchReaderBuilder::new_with_metadata(bytes, footer).build()? {
            let batch = batch?;
            let columns = schema.fields().iter().map(|field| match batch.column_by_name(field.name()) {
                Some(column) => column.clone(),
                None => absent(field.data_type(), batch.num_rows()),
            });
            batches.push(RecordBatch::try_new(schema.clone(), columns.collect())?);
        }
    }
    batches.push(new);
    let properties = WriterProperties::builder()
        .set_compression(Compression::ZSTD(ZstdLevel::try_new(3)?))
        .set_offset_index_disabled(true)
        .set_statistics_enabled(EnabledStatistics::Chunk);
    let mut record = Vec::new();
    let mut writer = ArrowWriter::try_new(&mut record, schema, Some(properties.build()))?;
    for batch in &batches {
        writer.write(batch)?;
    }
    writer.close()?;
    Ok(Some(record.into()))
}

#[cfg(test)]
mod tests {
    use std::fs::OpenOptions;

    use arrow::array::BinaryArray;
    use corpus_tools::library::row_keys_and_fingerprints::{fingerprint_rows, uuid};

    use super::*;

    #[test]
    fn core_shards_enter_a_batch_and_frozen_ones_do_not() {
        assert!(can_enter_a_batch("coco-captions/v4/core/all-00000.parquet"));
        assert!(can_enter_a_batch("coco-captions/v4/train/all-00000.parquet"));
        assert!(!can_enter_a_batch("coco-captions/v4/core/all-00000.tar"));
        assert!(!can_enter_a_batch("coco-captions/v4/test/frozen-00000.parquet"));
        assert!(!can_enter_a_batch("coco-captions/v4/source/all-00000.parquet"));
    }

    const SHARD: &str = "set/v4/train/all-00000.parquet";
    /// The rows of a captioned shard, in which each letter is a language with a caption.
    const ROWS: [&str; 4] = ["ab", "c", "abc", "ab"];
    const ENGLISH: &str = "set/v2/train/en-00000.parquet";
    const FRENCH: &str = "set/v2/train/fr-00000.parquet";

    fn pool() -> fu::ThreadPool {
        worker_pools_and_footprint::spawn(NonZeroUsize::new(2)).unwrap()
    }

    fn texts(texts: &[&str]) -> ArrayRef {
        Arc::new(StringArray::from(texts.to_vec()))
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

    fn read_bytes(shard: &Bytes) -> RecordBatch {
        let builder = ParquetRecordBatchReaderBuilder::try_new(shard.clone()).unwrap();
        let schema = builder.schema().clone();
        let batches: Vec<_> = builder.build().unwrap().map(Result::unwrap).collect();
        concat_batches(&schema, &batches).unwrap()
    }

    fn read(path: &Path) -> RecordBatch {
        read_bytes(&bucket_or_folder_store::map(path).unwrap())
    }

    /// A pass that writes from `in` to `out` and keeps its state in the folder.
    fn pass(folder: &Path) -> Pass {
        let store = Store::Folder { input: folder.join("in"), output: folder.join("out") };
        Pass::without_changes(store, folder.into(), Mode::Write)
    }

    fn handle(pass: &Pass, object: &Object) -> Result<(String, Total)> {
        let mut journal = OpenOptions::new().create(true).append(true).open(pass.state.join(JOURNAL))?;
        pass.handle(object, &mut Footprint::start(), &mut journal)
    }

    fn fingerprints(folder: &Path, rows: &[usize]) -> BTreeMap<usize, String> {
        let names = fingerprint_rows(&folder.join("in").join(SHARD), rows).unwrap();
        rows.iter().map(|row| (*row, names[row].fingerprint.clone())).collect()
    }

    /// Captions such as `old de`, one for each language of a row.
    fn language_lists(rows: [&str; 3], prefix: &str) -> ArrayRef {
        let element = Field::new("element", DataType::Utf8, true);
        let mut lists = ListBuilder::new(StringBuilder::new()).with_field(element);
        for row in rows {
            lists.append_value(row.split_whitespace().map(|language| Some(format!("{prefix}{language}"))));
        }
        Arc::new(lists.finish())
    }

    /// The places in `TRANSLATORS` of the three translators whose texts the shards hold today.
    const LARGE: usize = text_columns_and_folding::TRANSLATEGEMMA_27B;
    const MEDIUM: usize = 4;
    const SMALL: usize = 5;

    /// Row groups of two rows and of one, with the languages of each row by each translator.
    fn write_translated_shard(folder: &Path, translators: &[(usize, [&str; 3])]) -> RecordBatch {
        let uuids = |rows: [[u8; 16]; 3]| Arc::new(FixedSizeBinaryArray::try_from_iter(rows.iter()).unwrap());
        let mut columns: Vec<(String, ArrayRef)> = vec![
            ("key".into(), Arc::new(StringArray::from(vec!["a", "b", "c"]))),
            ("item".into(), uuids([[1; 16], [2; 16], [3; 16]])),
            ("source".into(), uuids([[4; 16], [5; 16], [6; 16]])),
        ];
        for &(translator, rows) in translators {
            let [captions, languages] = translator_columns(translator);
            columns.extend([(captions, language_lists(rows, "old ")), (languages, language_lists(rows, ""))]);
        }
        let batch = RecordBatch::try_from_iter(columns).unwrap();
        write_in_pairs(&folder.join("in").join(SHARD), &batch);
        batch
    }

    fn additions_list(folder: &Path, texts: &[(usize, &str, &str)]) -> Additions {
        additions_by(folder, LARGE, texts)
    }

    fn additions_by(folder: &Path, translator: usize, texts: &[(usize, &str, &str)]) -> Additions {
        let names = fingerprint_rows(&folder.join("in").join(SHARD), &[0, 1, 2]).unwrap();
        let mut rows = BTreeMap::<usize, Added>::new();
        for &(row, language, text) in texts {
            let added = rows.entry(row).or_default();
            (added.key, added.fingerprint) = (names[&row].key.clone(), names[&row].fingerprint.clone());
            added.texts.insert(language.into(), (translator, text.into()));
        }
        HashMap::from([(SHARD.into(), rows)])
    }

    fn run_additions(folder: &Path, captions: Captions, additions: Additions) -> Result<(RecordBatch, Counts)> {
        let pass = Pass { captions, additions, ..pass(folder) };
        let object = pass.store.find(SHARD)?.unwrap();
        let (_, total) = handle(&pass, &object)?;
        let shard =
            ParquetRecordBatchReaderBuilder::try_new(bucket_or_folder_store::map(&folder.join("out").join(SHARD))?)?;
        assert_eq!(shard.metadata().num_row_groups(), 2);
        let schema = shard.schema().clone();
        let batches: Vec<_> = shard.build()?.collect::<Result<_, _>>()?;
        Ok((concat_batches(&schema, &batches)?, total.added))
    }

    #[test]
    fn a_new_text_replaces_its_language_from_every_translator() {
        let folder = tempfile::tempdir().unwrap();
        let medium = TRANSLATORS[MEDIUM].1;
        assert_eq!([medium, TRANSLATORS[SMALL].1], ["translategemma12b", "nllb3b"], "the table changed its order");
        let old = write_translated_shard(
            folder.path(),
            &[(LARGE, ["fr", "de", "fr"]), (MEDIUM, ["de es", "de", "de"]), (SMALL, ["de mi", "", "de"])],
        );
        let additions = additions_list(folder.path(), &[(0, "de", "neu"), (0, "hi", "नया")]);
        // The same write removes a caption of the row that gets others
        let mut removed =
            ListedCaptions { fingerprint: additions[SHARD][&0].fingerprint.clone(), ..Default::default() };
        removed.captions.insert(Caption { model: medium.into(), language: "es".into(), text: "old es".into() });
        let captions = HashMap::from([(SHARD.into(), BTreeMap::from([(0, removed)]))]);
        let (new, counts) = run_additions(folder.path(), captions, additions).unwrap();

        assert_eq!((counts.rows, counts.texts, counts.new_languages), (1, 2, 1));
        assert_eq!([LARGE, MEDIUM, SMALL].map(|translator| counts.replaced[translator]), [0, 1, 1]);
        assert_eq!(&new["translategemma27b_languages"], &language_lists(["fr de hi", "de", "fr"], ""));
        assert_eq!(new["translategemma27b_captions"].as_list::<i32>().value(0).as_string::<i32>().value(1), "neu");
        assert_eq!(&new["translategemma12b_languages"], &language_lists(["", "de", "de"], ""));
        assert_eq!(&new["nllb3b_captions"], &language_lists(["mi", "", "de"], "old "));
        assert_eq!(new.schema(), old.schema());
        for name in ["key", "item", "source"] {
            assert_eq!(&new[name], &old[name], "{name}");
        }
    }

    #[test]
    fn a_shard_without_the_translator_gains_its_columns() {
        let folder = tempfile::tempdir().unwrap();
        let old = write_translated_shard(folder.path(), &[(SMALL, ["de", "", "mi"])]);
        let additions = additions_list(folder.path(), &[(0, "de", "de")]);
        let (new, counts) = run_additions(folder.path(), HashMap::new(), additions).unwrap();
        assert_eq!((counts.gained, counts.replaced[SMALL], counts.replaced.iter().sum::<usize>()), (1, 1, 1));
        assert_eq!(new.num_columns(), old.num_columns() + 2);
        for name in translator_columns(LARGE) {
            assert_eq!(&new[name.as_str()], &language_lists(["de", "", ""], ""));
            assert_eq!(new[name.as_str()].null_count(), 0);
        }
        assert_eq!(&new["nllb3b_languages"], &language_lists(["", "", "mi"], ""));
        assert_eq!(&new["item"], &old["item"]);
    }

    #[test]
    fn a_text_goes_into_the_columns_of_the_translator_it_names() {
        let folder = tempfile::tempdir().unwrap();
        let other = text_columns_and_folding::HY_MT3_7B;
        let old = write_translated_shard(folder.path(), &[(LARGE, ["fr de", "de", ""]), (SMALL, ["de", "", "mi"])]);
        let additions = additions_by(folder.path(), other, &[(0, "de", "neu"), (2, "hy", "նոր")]);
        let (new, counts) = run_additions(folder.path(), HashMap::new(), additions).unwrap();

        assert_eq!((counts.rows, counts.texts, counts.new_languages, counts.gained), (2, 2, 1, 1));
        assert_eq!([LARGE, SMALL, other].map(|translator| counts.replaced[translator]), [1, 1, 0]);
        assert_eq!(new.num_columns(), old.num_columns() + 2);
        let [captions, languages] = translator_columns(other);
        assert_eq!(&new[languages.as_str()], &language_lists(["de", "", "hy"], ""));
        assert_eq!(new[captions.as_str()].as_list::<i32>().value(0).as_string::<i32>().value(0), "neu");
        assert_eq!(new[captions.as_str()].null_count(), 0);
        // The row that got no text in German keeps the one it had, as does every other language.
        assert_eq!(&new["translategemma27b_languages"], &language_lists(["fr", "de", ""], ""));
        assert_eq!(&new["nllb3b_languages"], &language_lists(["", "", "mi"], ""));
        assert_eq!(&new["key"], &old["key"]);
    }

    #[test]
    fn a_shard_with_another_key_or_fingerprint_is_left_alone() {
        let folder = tempfile::tempdir().unwrap();
        write_translated_shard(folder.path(), &[(LARGE, ["fr", "", ""])]);
        for change in [|added: &mut Added| added.key = "z".into(), |added: &mut Added| added.fingerprint = "0".into()] {
            let mut additions = additions_list(folder.path(), &[(2, "de", "neu")]);
            change(additions.get_mut(SHARD).unwrap().get_mut(&2).unwrap());
            let error = run_additions(folder.path(), HashMap::new(), additions).err().unwrap().to_string();
            assert!(error.contains("in the list"), "{error}");
            assert!(!folder.path().join("out").exists());
        }
    }

    #[test]
    fn a_text_in_another_script_or_with_a_reference_is_refused() {
        let folder = tempfile::tempdir().unwrap();
        write_translated_shard(folder.path(), &[(LARGE, ["", "", ""])]);
        let texts = [
            (0, "ru", "Кот и пёс"),
            (0, "uk", "Кот и пёс"),
            (0, "ja", "データ"),
            (0, "fr", "L&#39;eau"),
            (0, "hi", "A cat"),
            (0, "hy", "Կատու և շուն։"),
            (0, "ka", "კატა და ძაღლი."),
            (0, "kk", "Қызыл көйлек киген әйел."),
            (1, "hy", "A cat"),
            (1, "ka", "Կատու"),
            (1, "kk", "Женщина в красном платье."),
            (1, "zh", "ひらがな"),
            (1, "sw", "1984"),
        ];
        let mut additions = additions_list(folder.path(), &texts);
        let refused = refuse(&mut additions, &mut pool()).unwrap();
        let reasons: Vec<_> = refused.iter().map(|text| (text.row, text.language.as_str(), text.reason)).collect();
        let script = "script";
        assert_eq!(
            reasons,
            [
                (0, "fr", "reference"),
                (0, "hi", script),
                (0, "uk", script),
                (1, "hy", script),
                (1, "ka", script),
                (1, "kk", script),
                (1, "sw", script),
                (1, "zh", script)
            ]
        );
        assert!(additions[SHARD][&0].texts.keys().eq(["hy", "ja", "ka", "kk", "ru"]));
        assert!(!additions[SHARD].contains_key(&1));
    }

    #[test]
    fn a_list_with_one_language_twice_for_a_row_is_refused() {
        let folder = tempfile::tempdir().unwrap();
        let path = folder.path().join("list.parquet");
        let same = |text: &str| Arc::new(StringArray::from(vec![text; 2])) as ArrayRef;
        let mut columns = vec![("row", Arc::new(Int64Array::from(vec![7, 7])) as ArrayRef)];
        columns.extend([("shard", same(SHARD)), ("key", same("a")), ("row_sha256", same("0"))]);
        columns.extend([("model", same(TRANSLATORS[LARGE].1)), ("language", same("de"))]);
        columns.push(("text", texts(&["eins", "zwei"])));
        write_in_pairs(&path, &RecordBatch::try_from_iter(columns).unwrap());
        let error = read_additions(&[path]).err().unwrap().to_string();
        assert!(error.contains("two texts in de"), "{error}");
    }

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
        RowKind::of(footer.schema(), None).unwrap().name(&batch, &mut names).unwrap();
        assert_eq!(names.items[0], names.items[2]);
        let target = target(&footer).unwrap();
        let tail = tail(footer.metadata(), &target, &names, &Edits::new(), body as u64).unwrap();
        let new = Bytes::from([&old[..body], &tail].concat());
        let pieces = Pieces { size: new.len() as u64, parts: vec![(0, new.clone())] };
        check_written(pieces, &names, &Edits::new(), 3).unwrap();

        let reader = ParquetRecordBatchReaderBuilder::try_new(new).unwrap();
        let new = ArrowReaderMetadata::try_new(reader.metadata().clone(), Default::default()).unwrap();
        assert!(!super::target(&new).unwrap().adds);
        let read = reader.build().unwrap().next().unwrap().unwrap();
        assert_eq!(read.column_by_name("english"), batch.column_by_name("english"));
        assert_eq!(read.column_by_name("corpus"), batch.column_by_name("source"));
        assert_eq!(read.schema().field_with_name("source").unwrap().data_type(), &uuid_type());
    }

    fn letter_lists(rows: &[&str], suffix: &str) -> ArrayRef {
        let mut lists = ListBuilder::new(StringBuilder::new());
        for row in rows {
            lists.append_value(row.chars().map(|letter| Some(format!("{letter}{suffix}"))));
        }
        Arc::new(lists.finish())
    }

    /// Two row groups of two rows, in which each letter is a language with a caption.
    fn write_captioned_shard(folder: &Path, languages: &[&str]) -> Bytes {
        write_captioned_shard_with(folder, languages, " caption")
    }

    fn write_captioned_shard_with(folder: &Path, languages: &[&str], suffix: &str) -> Bytes {
        let pictures = ROWS.map(str::as_bytes).to_vec();
        let batch = RecordBatch::try_from_iter([
            ("jpg", Arc::new(BinaryArray::from(pictures)) as ArrayRef),
            ("english", texts(&["one", "two", "three", "four"])),
            ("small_captions", letter_lists(&ROWS, " caption")),
            ("small_languages", letter_lists(languages, "")),
            ("large_captions", letter_lists(&ROWS, suffix)),
            ("large_languages", letter_lists(&ROWS, "")),
        ]);
        let path = folder.join("in").join(SHARD);
        write_in_pairs(&path, &batch.unwrap());
        bucket_or_folder_store::map(&path).unwrap()
    }

    fn captions_list(folder: &Path, captions: &[(usize, &str)]) -> Captions {
        let rows: BTreeSet<_> = captions.iter().map(|(row, _)| *row).collect();
        let names = fingerprint_rows(&folder.join("in").join(SHARD), &rows.into_iter().collect::<Vec<_>>()).unwrap();
        let mut listed = BTreeMap::<usize, ListedCaptions>::new();
        for &(row, language) in captions {
            let caption =
                Caption { model: "small".into(), language: language.into(), text: format!("{language} caption") };
            let row_listed = listed.entry(row).or_default();
            row_listed.fingerprint = names[&row].fingerprint.clone();
            row_listed.captions.insert(caption);
        }
        HashMap::from([(SHARD.into(), listed)])
    }

    fn handle_shard(folder: &Path, captions: Captions, cut: BTreeMap<usize, String>, mode: Mode) -> Result<Total> {
        let cuts = if cut.is_empty() { HashMap::new() } else { HashMap::from([(SHARD.into(), cut)]) };
        let pass = Pass { cuts, captions, references: References::Read, mode, ..pass(folder) };
        let object = pass.store.find(SHARD)?.unwrap();
        Ok(handle(&pass, &object)?.1)
    }

    fn run_captions(folder: &Path, captions: Captions, cut: BTreeMap<usize, String>) -> Result<(Bytes, Total)> {
        let total = handle_shard(folder, captions, cut, Mode::Write)?;
        Ok((bucket_or_folder_store::map(&folder.join("out").join(SHARD))?, total))
    }

    /// The record of rows withheld from the shard, in the folder read or in the one written.
    fn record(folder: &Path, side: &str) -> PathBuf {
        folder.join(side).join(record_key(SHARD, WITHHELD).unwrap())
    }

    #[test]
    fn a_row_that_loses_captions_stays_in_its_place() {
        let folder = tempfile::tempdir().unwrap();
        let old = write_captioned_shard(folder.path(), &ROWS);
        let (new, total) =
            run_captions(folder.path(), captions_list(folder.path(), &[(2, "b")]), BTreeMap::new()).unwrap();
        assert_eq!((total.edited, total.captions, total.extended), (1, 1, 1));
        let batch = read_bytes(&new);
        assert_eq!(&batch["small_captions"], &letter_lists(&["ab", "c", "ac", "ab"], " caption"));
        assert_eq!(&batch["small_languages"], &letter_lists(&["ab", "c", "ac", "ab"], ""));
        for name in ["jpg", "english", "large_captions", "large_languages"] {
            assert_eq!(&batch[name], &read_bytes(&old)[name], "{name}");
        }

        // The shard has names now, so nothing but the lists of the other row group changes
        fs::copy(folder.path().join("out").join(SHARD), folder.path().join("in").join(SHARD)).unwrap();
        let captions = captions_list(folder.path(), &[(1, "c")]);
        let (newer, _) = run_captions(folder.path(), captions, BTreeMap::new()).unwrap();
        let newer_batch = read_bytes(&newer);
        assert_eq!(&newer_batch["small_captions"], &letter_lists(&["ab", "", "ac", "ab"], " caption"));
        assert_eq!(&newer_batch["small_languages"], &letter_lists(&["ab", "", "ac", "ab"], ""));
        assert_eq!(newer_batch["small_captions"].null_count(), 0);
        assert_eq!((&newer_batch["item"], &newer_batch["source"]), (&batch["item"], &batch["source"]));
        let group = |shard: &Bytes| {
            let shard = ParquetRecordBatchReaderBuilder::try_new(shard.clone()).unwrap();
            shard.metadata().row_group(1).columns().iter().map(|chunk| chunk.byte_range()).collect::<Vec<_>>()
        };
        assert_eq!(group(&newer), group(&new));
    }

    #[test]
    fn captions_that_stay_are_read_as_characters() {
        let folder = tempfile::tempdir().unwrap();
        write_captioned_shard_with(folder.path(), &ROWS, " d&#39;un");
        let captions = captions_list(folder.path(), &[(2, "b")]);
        let (new, total) = run_captions(folder.path(), captions, fingerprints(folder.path(), &[3])).unwrap();
        assert_eq!((total.withheld, total.captions, total.references), (1, 1, 6));
        assert_eq!(&read_bytes(&new)["large_captions"], &letter_lists(&["ab", "c", "abc"], " d'un"));
        assert_eq!(&read_bytes(&new)["small_captions"], &letter_lists(&["ab", "c", "ac"], " caption"));
    }

    #[test]
    fn a_shard_loses_rows_and_captions_in_one_write() {
        let folder = tempfile::tempdir().unwrap();
        let old = write_captioned_shard(folder.path(), &ROWS);
        let captions = captions_list(folder.path(), &[(0, "a"), (1, "c")]);
        let cut = BTreeMap::from([(0, captions[SHARD][&0].fingerprint.clone())]);
        let (new, total) = run_captions(folder.path(), captions, cut).unwrap();
        assert_eq!((total.withheld, total.edited, total.captions), (1, 1, 1));
        let batch = read_bytes(&new);
        assert_eq!(&batch["small_captions"], &letter_lists(&["", "abc", "ab"], " caption"));
        assert_eq!(&batch["small_languages"], &letter_lists(&["", "abc", "ab"], ""));
        assert_eq!(&batch["english"], &read_bytes(&old)["english"].slice(1, 3));
        assert_eq!(&read(&record(folder.path(), "out"))["small_captions"], &letter_lists(&["ab"], " caption"));
    }

    #[test]
    fn a_packed_shard_is_named_only_by_its_packer() {
        let folder = tempfile::tempdir().unwrap();
        let path = folder.path().join("in").join(SHARD);
        let packed = vec![
            ("key", texts(&["001f9d046e6e136d"])),
            ("tar_byte_offset", Arc::new(Int64Array::from(vec![512])) as ArrayRef),
            ("small_captions", letter_lists(&["a"], " caption")),
        ];
        write_parquet(&path, &RecordBatch::try_from_iter(packed.clone()).unwrap(), None);
        let refusal =
            handle_shard(folder.path(), Captions::new(), BTreeMap::new(), Mode::Write).err().unwrap().to_string();
        assert!(refusal.contains("when it is packed"), "{refusal}");

        let name = Arc::new(FixedSizeBinaryArray::try_from_iter([[7u8; 16]].iter()).unwrap()) as ArrayRef;
        let named = [packed, vec![("item", name.clone()), ("source", name)]].concat();
        write_parquet(&path, &RecordBatch::try_from_iter(named).unwrap(), None);
        assert_eq!(handle_shard(folder.path(), Captions::new(), BTreeMap::new(), Mode::Write).unwrap().skipped, 1);
        assert!(!folder.path().join("out").exists());
    }

    #[test]
    fn a_shard_that_differs_from_the_list_is_left_alone() {
        let folder = tempfile::tempdir().unwrap();
        let refusal = |captions| {
            let error = run_captions(folder.path(), captions, BTreeMap::new()).err().unwrap().to_string();
            assert!(!folder.path().join("out").exists());
            error
        };
        write_captioned_shard(folder.path(), &ROWS);
        assert!(refusal(captions_list(folder.path(), &[(0, "a"), (1, "z")])).contains("0 times"));
        let mut changed = captions_list(folder.path(), &[(0, "a")]);
        changed.get_mut(SHARD).unwrap().get_mut(&0).unwrap().fingerprint = "0123456789abcdef".into();
        assert!(refusal(changed).contains("in the list"));
        write_captioned_shard(folder.path(), &["ab", "cd", "abc", "ab"]);
        assert!(refusal(captions_list(folder.path(), &[(0, "a")])).contains("do not match their languages"));
    }

    #[test]
    fn an_older_record_gets_the_columns_that_its_shard_gained() {
        let folder = tempfile::tempdir().unwrap();
        write_captioned_shard(folder.path(), &ROWS);
        let withheld = RecordBatch::try_from_iter([
            ("jpg", Arc::new(BinaryArray::from(vec![b"z".as_slice()])) as ArrayRef),
            ("english", texts(&["zero"])),
            ("small_captions", letter_lists(&["z"], " caption")),
            ("small_languages", letter_lists(&["z"], "")),
        ]);
        write_parquet(&record(folder.path(), "in"), &withheld.unwrap(), None);
        run_captions(folder.path(), Captions::new(), fingerprints(folder.path(), &[0])).unwrap();
        let record = read(&record(folder.path(), "out"));
        assert_eq!(&record["english"], &texts(&["zero", "one"]));
        assert_eq!(&record["large_captions"], &letter_lists(&["", "ab"], " caption"));
        assert_eq!(&record["large_languages"], &letter_lists(&["", "ab"], ""));
        assert_eq!(record["large_captions"].null_count(), 0);
    }

    #[test]
    fn plan_refuses_what_write_refuses() {
        let folder = tempfile::tempdir().unwrap();
        let refusals = |cut: BTreeMap<usize, String>| {
            [Mode::Plan, Mode::Write].map(|mode| {
                let refusal = handle_shard(folder.path(), Captions::new(), cut.clone(), mode).err().unwrap();
                assert!(!folder.path().join("out").exists());
                refusal.to_string()
            })
        };
        write_captioned_shard(folder.path(), &ROWS);
        let found = &fingerprints(folder.path(), &[0])[&0];
        let changed = format!("row 0 is {found} now, and 0123456789abcdef in the list");
        assert_eq!(refusals(BTreeMap::from([(0, "0123456789abcdef".into())])), [changed.clone(), changed]);
        assert_eq!(refusals(fingerprints(folder.path(), &[0, 1, 2, 3])), ["every one of its rows is listed"; 2]);

        let extra = texts(&["kept"]);
        let record_batch = RecordBatch::try_from_iter([("english", extra.clone()), ("extra", extra)]).unwrap();
        write_parquet(&record(folder.path(), "in"), &record_batch, None);
        let record_refusal = "its withheld rows have a column extra that it has not";
        assert_eq!(refusals(fingerprints(folder.path(), &[0])), [record_refusal; 2]);

        // A column that counts rows is refused before the record is read
        let counted = RecordBatch::try_from_iter([
            ("english", texts(&["one", "two"])),
            ("partner_rows", Arc::new(Int64Array::from(vec![1, 0])) as ArrayRef),
        ]);
        write_parquet(&folder.path().join("in").join(SHARD), &counted.unwrap(), None);
        assert_eq!(refusals(fingerprints(folder.path(), &[0])), ["its column partner_rows counts rows"; 2]);

        // A row without its file has no name, which `plan` finds as `write` does
        let files = Arc::new(BinaryArray::from_opt_vec(vec![Some(b"a".as_slice()), None])) as ArrayRef;
        write_parquet(
            &folder.path().join("in").join(SHARD),
            &RecordBatch::try_from_iter([("jpg", files)]).unwrap(),
            None,
        );
        assert_eq!(refusals(BTreeMap::new()), ["row 1 has no file"; 2]);
    }

    #[test]
    fn a_journal_skips_a_shard_only_where_the_store_replaces_it() {
        let folder = tempfile::tempdir().unwrap();
        write_captioned_shard(folder.path(), &ROWS);
        let finished = HashMap::from([(SHARD.to_string(), String::new())]);
        let apart = Pass { finished: finished.clone(), ..pass(folder.path()) };
        let object = apart.store.find(SHARD).unwrap().unwrap();
        assert_eq!(handle(&apart, &object).unwrap().0, "picture jpg");
        let input = folder.path().join("in");
        let store = Store::Folder { input: input.clone(), output: input };
        let in_place = Pass { store, finished, ..pass(folder.path()) };
        assert_eq!(handle(&in_place, &object).unwrap().0, "finished before");
    }

    #[test]
    fn a_journal_keeps_an_etag_as_the_bucket_gives_it() {
        let folder = tempfile::tempdir().unwrap();
        let path = folder.path().join(JOURNAL);
        let old = Object { key: SHARD.into(), size: 7, etag: "\"0a-2\"".into(), modified: None };
        let new = Stored { etag: "\"0b\"".into(), checksum: "abc=".into(), size: 9, sent: 5 };
        let added = Counts { texts: 6, ..Default::default() };
        let total = Total {
            rows: 3,
            withheld: 1,
            captions: 2,
            references: 4,
            names: 8,
            added,
            given: 10,
            ..Default::default()
        };
        write_journal(&mut open_lines(&path).unwrap(), SHARD, "text", &total, Some(&old), &new).unwrap();
        let lines = fs::read_to_string(&path).unwrap();
        let expected = format!("{SHARD}\ttext\t2\t1\t7\t\"0a-2\"\t9\t\"0b\"\tabc=\t5\t2\t4\t8\t6\t10\n");
        assert_eq!(lines.split_once('\t').unwrap().1, expected);
        assert_eq!(read_finished(&path, &WRITTEN).unwrap()[SHARD], new.etag);
    }

    #[test]
    fn a_line_that_a_stop_left_unfinished_is_cut() {
        let folder = tempfile::tempdir().unwrap();
        let path = folder.path().join(JOURNAL);
        fs::write(&path, "whole\nhal").unwrap();
        drop(open_lines(&path).unwrap());
        assert_eq!(fs::read_to_string(&path).unwrap(), "whole\n");
    }

    #[test]
    fn a_journal_of_another_verb_is_refused() {
        let folder = tempfile::tempdir().unwrap();
        let path = folder.path().join(JOURNAL);
        fs::write(&path, format!("now\t{SHARD}\t10\t\"a\"\t12\t\"b\"\tc\t2\n")).unwrap();
        let error = read_finished(&path, &WRITTEN).unwrap_err().to_string();
        assert!(error.contains("give each verb its own state folder"), "{error}");
    }

    #[test]
    fn listed_rows_move_once_and_changed_rows_not_at_all() {
        let folder = tempfile::tempdir().unwrap();
        let write_answers = |path: &Path, answers: &[&str]| {
            write_in_pairs(path, &RecordBatch::try_from_iter([("answer", texts(answers))]).unwrap());
            bucket_or_folder_store::map(path).unwrap()
        };
        let answers = |shard: Bytes| -> Vec<String> {
            let batch = read_bytes(&shard);
            batch["answer"].as_string::<i32>().iter().flatten().map(String::from).collect()
        };
        let path = folder.path().join("old");
        let bytes = write_answers(&path, &["a", "b", "c", "d", "e"]);
        let old = ArrowReaderMetadata::load(&bytes, ArrowReaderOptions::new()).unwrap();
        let fingerprints = fingerprint_rows(&path, &[2, 4]).unwrap();
        let rows: BTreeMap<_, _> = [2, 4].map(|row| (row, fingerprints[&row].fingerprint.clone())).into();
        let cut = Cut { bytes, old: &old, rows: &rows, edits: &Edits::new() };
        let named = Target::same(&old);

        let new = folder.path().join("new");
        let withheld = cut.write(&named, &Names::default(), File::create(&new).unwrap()).unwrap();
        assert_eq!(answers(bucket_or_folder_store::map(&new).unwrap()), ["a", "b", "d"]);

        let known_path = folder.path().join("known");
        let known = write_answers(&known_path, &["z", "c"]);
        let record = super::record(&withheld, rows.values().cloned(), Some((&known_path, known))).unwrap().unwrap();
        assert_eq!(answers(record), ["z", "c", "e"]);
    }

    fn text_lists(rows: &[&[String]]) -> ArrayRef {
        let mut lists = ListBuilder::new(StringBuilder::new());
        for row in rows {
            lists.append_value(row.iter().map(Some));
        }
        Arc::new(lists.finish())
    }

    /// The spatial captions of a row, and the same with their subject and object swapped.
    fn spatial_captions(row: usize) -> [Vec<String>; 2] {
        [
            vec![format!("a cup on a table {row}")],
            vec![format!("a table on a cup {row}"), format!("a table under {row}")],
        ]
    }

    /// Named rows in row groups of two rows and of one.
    fn write_named_shard(folder: &Path) -> Bytes {
        let uuids =
            |rows: [[u8; 16]; 3]| Arc::new(FixedSizeBinaryArray::try_from_iter(rows.iter()).unwrap()) as ArrayRef;
        let batch = RecordBatch::try_from_iter([
            ("key", texts(&["a", "b", "c"])),
            ("captions", text_lists(&[&["a man sits".into()], &[], &["a man stands".into()]])),
            ("item", uuids([[1; 16], [2; 16], [3; 16]])),
            ("source", uuids([[4; 16], [5; 16], [6; 16]])),
        ]);
        let path = folder.join("in").join(SHARD);
        write_in_pairs(&path, &batch.unwrap());
        bucket_or_folder_store::map(&path).unwrap()
    }

    /// A list that gives these rows their `spatial_captions`, with these fingerprints.
    fn write_columns_list(folder: &Path, rows: &[usize], fingerprints: Vec<String>) -> PathBuf {
        let path = folder.join("list.parquet");
        let [spatial, swapped]: [Vec<_>; 2] =
            std::array::from_fn(|at| rows.iter().map(|&row| spatial_captions(row)[at].clone()).collect());
        let batch = RecordBatch::try_from_iter([
            ("shard", Arc::new(StringArray::from(vec![SHARD; rows.len()])) as ArrayRef),
            ("row", Arc::new(Int64Array::from_iter_values(rows.iter().map(|&row| i64::try_from(row).unwrap())))),
            ("row_sha256", Arc::new(StringArray::from(fingerprints))),
            ("spatial_captions", text_lists(&spatial.iter().map(Vec::as_slice).collect::<Vec<_>>())),
            ("swapped_spatial_captions", text_lists(&swapped.iter().map(Vec::as_slice).collect::<Vec<_>>())),
        ]);
        write_in_pairs(&path, &batch.unwrap());
        path
    }

    fn run_columns(folder: &Path, list: PathBuf, existing: Existing) -> Result<Total> {
        let pass = Pass { new_columns: read_new_columns(&[list], existing)?, ..pass(folder) };
        let object = pass.store.find(SHARD)?.unwrap();
        Ok(handle(&pass, &object)?.1)
    }

    fn footer(shard: &Bytes) -> ParquetMetaData {
        ParquetRecordBatchReaderBuilder::try_new(shard.clone()).unwrap().metadata().as_ref().clone()
    }

    fn written_shard(folder: &Path) -> Bytes {
        bucket_or_folder_store::map(&folder.join("out").join(SHARD)).unwrap()
    }

    #[test]
    fn listed_columns_follow_the_old_bytes() {
        let folder = tempfile::tempdir().unwrap();
        let old = write_named_shard(folder.path());
        let listed = fingerprints(folder.path(), &[0, 2]).into_values().collect();
        let list = write_columns_list(folder.path(), &[0, 2], listed);
        let total = run_columns(folder.path(), list, Existing::Refuse).unwrap();
        assert_eq!((total.given, total.extended), (2, 1));

        let new = written_shard(folder.path());
        let body = old.len() - 8 - u32::from_le_bytes(old[old.len() - 8..][..4].try_into().unwrap()) as usize;
        assert_eq!(new[..body], old[..body]);
        for (old_group, new_group) in footer(&old).row_groups().iter().zip(footer(&new).row_groups()) {
            let (kept, added) = new_group.columns().split_at(old_group.num_columns());
            let kept: Vec<_> = kept.iter().map(|chunk| chunk.byte_range()).collect();
            assert_eq!(kept, old_group.columns().iter().map(|chunk| chunk.byte_range()).collect::<Vec<_>>());
            let paths: Vec<_> = added.iter().map(|chunk| chunk.column_path().string()).collect();
            assert_eq!(paths, ["spatial_captions.list.item", "swapped_spatial_captions.list.item"]);
            assert!(added.iter().all(|chunk| chunk.byte_range().0 >= body as u64));
        }

        let (old, new) = (read_bytes(&old), read_bytes(&new));
        for name in ["key", "captions", "item", "source"] {
            assert_eq!(&new[name], &old[name], "{name}");
        }
        let expected = |at: usize| text_lists(&[&spatial_captions(0)[at][..], &[], &spatial_captions(2)[at][..]]);
        assert_eq!(&new["spatial_captions"], &expected(0));
        assert_eq!(&new["swapped_spatial_captions"], &expected(1));
        assert_eq!(new["spatial_captions"].null_count(), 0);
    }

    #[test]
    fn a_row_with_another_fingerprint_is_refused() {
        let folder = tempfile::tempdir().unwrap();
        write_named_shard(folder.path());
        let found = fingerprints(folder.path(), &[1])[&1].clone();
        let list = write_columns_list(folder.path(), &[1], vec!["0123456789abcdef".into()]);
        let error = run_columns(folder.path(), list, Existing::Refuse).err().unwrap();
        assert_eq!(error.to_string(), format!("row 1 is {found} now, and 0123456789abcdef in the list"));
        assert!(!folder.path().join("out").exists());
    }

    #[test]
    fn a_column_the_shard_has_is_refused_unless_it_is_replaced() {
        let folder = tempfile::tempdir().unwrap();
        write_named_shard(folder.path());
        let listed = fingerprints(folder.path(), &[0, 2]).into_values().collect();
        run_columns(folder.path(), write_columns_list(folder.path(), &[0, 2], listed), Existing::Refuse).unwrap();
        fs::rename(folder.path().join("out").join(SHARD), folder.path().join("in").join(SHARD)).unwrap();
        let again =
            || write_columns_list(folder.path(), &[1], fingerprints(folder.path(), &[1]).into_values().collect());
        let error = run_columns(folder.path(), again(), Existing::Refuse).err().unwrap();
        assert_eq!(error.to_string(), "it has a column spatial_captions already, which `--existing replace` replaces");
        assert!(!folder.path().join("out").join(SHARD).exists());

        let total = run_columns(folder.path(), again(), Existing::Replace).unwrap();
        assert_eq!((total.given, total.extended), (1, 1));
        let (old, new) = (read(&folder.path().join("in").join(SHARD)), read_bytes(&written_shard(folder.path())));
        assert_eq!(new.schema(), old.schema());
        assert_eq!(&new["spatial_captions"], &text_lists(&[&[], &spatial_captions(1)[0][..], &[]]));
        assert_eq!(&new["captions"], &old["captions"]);
    }

    fn name(text: &str) -> Uuid {
        uuid("text", &[text.as_bytes()])
    }

    /// One row for each text, with its item and its source.
    fn write_text_shard(folder: &Path, key: &str, rows: &[(&str, Uuid, Uuid)]) {
        let uuids = |uuids: Vec<Uuid>| Arc::new(FixedSizeBinaryArray::try_from_iter(uuids.iter()).unwrap()) as ArrayRef;
        let texts: Vec<_> = rows.iter().map(|(text, ..)| *text).collect();
        let batch = RecordBatch::try_from_iter([
            ("positive", Arc::new(StringArray::from(texts)) as ArrayRef),
            ("source_query", Arc::new(StringArray::from(vec!["R&amp;D"; rows.len()]))),
            ("item", uuids(rows.iter().map(|(_, item, _)| *item).collect())),
            ("source", uuids(rows.iter().map(|(.., source)| *source).collect())),
        ]);
        write_parquet(&folder.join("in").join(key), &batch.unwrap(), None);
    }

    fn write_english(folder: &Path) {
        let row = |text| (text, name(text), name(text));
        write_text_shard(folder, ENGLISH, &[row("A&amp;M"), row("plain")]);
    }

    fn write_french(folder: &Path) {
        let row = |text, english| (text, name(text), name(english));
        write_text_shard(folder, FRENCH, &[row("l'A et M", "A&amp;M"), row("simple", "plain")]);
    }

    fn renaming_pass(folder: &Path) -> Pass {
        let prefixes = vec![("set/v2".into(), vec!["positive".into()])];
        Pass { references: References::Read, prefixes, ..pass(folder) }
    }

    /// Finds the names in every shard, then writes those listed.
    fn run_renames(folder: &Path, keys: &[&str]) -> Result<Vec<Total>> {
        let (mut pass, mut pool, mut footprint) = (renaming_pass(folder), pool(), Footprint::start());
        let shards = pass.store.list("")?;
        pass.renamed = pass.find_renamed(&shards, &mut pool, &mut footprint)?;
        let written = shards.iter().filter(|object| keys.contains(&object.key.as_str()));
        let totals = written.map(|object| Ok(handle(&pass, object)?.1)).collect::<Result<_>>()?;
        pass.store = pass.store.written();
        pass.check_renamed(&pass.store.list("")?, &mut pool, &mut footprint)?;
        Ok(totals)
    }

    #[test]
    fn a_translation_follows_the_new_name_of_its_passage() {
        let folder = tempfile::tempdir().unwrap();
        write_english(folder.path());
        write_french(folder.path());
        let totals = run_renames(folder.path(), &[ENGLISH, FRENCH]).unwrap();
        assert_eq!(totals.iter().map(|total| (total.references, total.names)).collect::<Vec<_>>(), [(1, 1), (0, 1)]);
        let english = read(&folder.path().join("out").join(ENGLISH));
        assert_eq!(english["positive"].as_string::<i32>().value(0), "A&M");
        assert_eq!(english["source_query"].as_string::<i32>().value(0), "R&amp;D");
        assert_eq!(uuids(&english, "item"), [name("A&M"), name("plain")]);
        assert_eq!(uuids(&english, "source"), [name("A&M"), name("plain")]);
        let french = read(&folder.path().join("out").join(FRENCH));
        assert_eq!(uuids(&french, "item"), [name("l'A et M"), name("simple")]);
        assert_eq!(uuids(&french, "source"), [name("A&M"), name("plain")]);
    }

    #[test]
    fn a_translation_without_its_passage_is_refused_before_any_write() {
        let folder = tempfile::tempdir().unwrap();
        write_french(folder.path());
        let error = run_renames(folder.path(), &[FRENCH]).err().unwrap().to_string();
        assert!(error.contains("is no item of these shards"), "{error}");
        assert!(!folder.path().join("out").exists() && !folder.path().join("renamed.tsv").exists());
    }

    #[test]
    fn a_run_that_leaves_out_the_translations_is_refused() {
        let folder = tempfile::tempdir().unwrap();
        write_english(folder.path());
        write_french(folder.path());
        let mut pass = renaming_pass(folder.path());
        pass.prefixes = vec![("set/v2/train/en-".into(), vec!["positive".into()])];
        let (shards, mut pool) = (pass.list_shards().unwrap(), pool());
        let error = pass.find_renamed(&shards, &mut pool, &mut Footprint::start());
        let error = error.unwrap_err().to_string();
        assert!(error.starts_with(FRENCH), "{error}");
        assert!(!folder.path().join("renamed.tsv").exists());
    }

    #[test]
    fn a_pass_that_stopped_still_knows_the_names_it_changed() {
        let folder = tempfile::tempdir().unwrap();
        write_english(folder.path());
        write_french(folder.path());
        run_renames(folder.path(), &[ENGLISH]).unwrap();
        fs::copy(folder.path().join("out").join(ENGLISH), folder.path().join("in").join(ENGLISH)).unwrap();
        run_renames(folder.path(), &[FRENCH]).unwrap();
        assert_eq!(uuids(&read(&folder.path().join("out").join(FRENCH)), "source"), [name("A&M"), name("plain")]);
    }

    #[test]
    fn a_row_named_by_its_document_keeps_its_names() {
        let folder = tempfile::tempdir().unwrap();
        let (section, document) = (uuid("section", &[b"7"]), uuid("document", &[b"3"]));
        write_text_shard(folder.path(), ENGLISH, &[("A&amp;M", section, document)]);
        run_renames(folder.path(), &[ENGLISH]).unwrap();
        let batch = read(&folder.path().join("out").join(ENGLISH));
        assert_eq!(batch["positive"].as_string::<i32>().value(0), "A&M");
        assert_eq!((uuids(&batch, "item"), uuids(&batch, "source")), (vec![section], vec![document]));
    }

    fn run_arguments(arguments: &[&str]) {
        let arguments = ["rewrite_bucket_shards", "--threads", "2"].iter().chain(arguments);
        let Arguments { verb, threads } = Arguments::try_parse_from(arguments).unwrap();
        let mut footprint = Footprint::start();
        match verb {
            Verb::Plan(request) => run(Mode::Plan, request, threads, &mut footprint),
            Verb::Write(request) => run(Mode::Write, request, threads, &mut footprint),
            Verb::ListCopies(request) => list_copies(request, threads, &mut footprint),
        }
        .unwrap();
    }

    /// A shard whose rows show the items of these numbers, with texts parted by a bar.
    fn write_items(path: &Path, items: &[u8], columns: &[(&str, &[&str])]) {
        let uuids: ArrayRef =
            Arc::new(FixedSizeBinaryArray::try_from_iter(items.iter().map(|&item| [item; 16])).unwrap());
        let lists = columns.iter().map(|(name, rows)| {
            let mut lists =
                ListBuilder::new(StringBuilder::new()).with_field(Field::new("element", DataType::Utf8, true));
            rows.iter().for_each(|row| lists.append_value(row.split('|').filter(|text| !text.is_empty()).map(Some)));
            let lists: ArrayRef = match SINGLE_TEXTS.contains(name) {
                true => texts(rows),
                false => Arc::new(lists.finish()),
            };
            (*name, lists)
        });
        let names = NAME_COLUMNS.iter().map(|name| (*name, uuids.clone()));
        write_in_pairs(path, &RecordBatch::try_from_iter(lists.chain(names)).unwrap());
    }

    /// The texts of each row, as `write_items` takes them.
    fn read_items(path: &Path, column: &str) -> Vec<String> {
        let batch = read(path);
        let (rows, mut texts) = (TextRows::new(&batch[column]).unwrap(), Vec::new());
        let row = |row| {
            rows.row(row, &mut texts);
            texts.join("|")
        };
        (0..batch.num_rows()).map(row).collect()
    }

    #[test]
    fn the_first_row_of_an_item_gets_the_texts_of_its_copies_before_they_are_cut() {
        let folder = tempfile::tempdir().unwrap();
        let folder = folder.path();
        let path = |name: &str| folder.join(name).to_str().unwrap().to_string();
        let (kept, copied) = ("small/v4/train/all-00000.parquet", "large/v4/train/all-00000.parquet");
        write_items(
            &folder.join(kept),
            &[1, 2, 3],
            &[
                ("original_caption_english", &["A dog", "a cat", "a cow"]),
                ("original_grounding", &["airport", "", ""]),
                ("other_class_grounding", &["ship|harbor", "", ""]),
                ("qwen35_anticaption_english", &["a bird|a red dog", "", ""]),
                ("nllb3b_captions", &["", "ein Kater", ""]),
                ("nllb3b_languages", &["", "de", ""]),
            ],
        );
        write_items(
            &folder.join(copied),
            &[4, 1, 2, 1],
            &[
                ("original_caption_english", &["a hen", " a DOG |a red dog", "A cat ", "one dog"]),
                ("original_grounding", &["", "ship", "", "Airport"]),
                ("other_class_grounding", &["", "plane", "ship", ""]),
                ("translategemma27b_captions", &["", "un chien", "un chat", "een hond"]),
                ("translategemma27b_languages", &["", "fr", "fr", "nl"]),
            ],
        );
        let root = path("");
        let list = |lists: &str| {
            run_arguments(&[
                "list-copies",
                "--input",
                &root,
                "--output",
                &root,
                "--lists",
                &path(lists),
                "small/v4",
                "large/v4",
            ]);
            fs::read_to_string(folder.join(lists).join("copies.tsv")).unwrap().lines().count() - 1
        };
        assert_eq!(list("first"), 0);
        let columns = path(&format!("first/columns/{kept}"));
        let write = ["write", "--input", &root, "--output", &root, "--state", &path("state"), "small", "large"];
        run_arguments(&[&write, ["--new-columns", &columns, "--existing", "replace"].as_slice()].concat());
        let row = |column: &str| read_items(&folder.join(kept), column);
        assert_eq!(row("original_caption_english"), ["A dog|a red dog|one dog", "a cat", "a cow"]);
        assert_eq!(row("original_grounding"), ["airport|ship", "", ""]);
        assert_eq!(row("other_class_grounding"), ["harbor", "ship", ""]);
        // The second wrong caption came true with the text that arrived, and the first stays first
        assert_eq!(row("qwen35_anticaption_english"), ["a bird|", "", ""]);
        assert_eq!(row("translategemma27b_captions"), ["un chien", "", ""]);
        assert_eq!(row("nllb3b_captions"), ["", "ein Kater", ""]);

        assert_eq!(list("second"), 3);
        assert!(!folder.join("second/columns").exists());
        run_arguments(&[&write, ["--copies", &path("second/copies.tsv")].as_slice()].concat());
        assert_eq!(read_items(&folder.join(copied), "original_caption_english"), ["a hen"]);
        let record = folder.join("large/v4/source/copies/all-00000.parquet");
        assert_eq!(read_items(&record, "original_caption_english"), [" a DOG |a red dog", "A cat ", "one dog"]);
    }

    #[test]
    fn rows_that_others_count_take_no_part_and_a_single_text_goes_into_a_list() {
        let folder = tempfile::tempdir().unwrap();
        let folder = folder.path();
        let shard = |set: &str, number: usize| folder.join(format!("{set}/v4/train/all-{number:05}.parquet"));
        write_items(&shard("sounds", 0), &[1, 2], &[("original_description", &["rain", "wind"])]);
        write_items(&shard("sounds", 1), &[1, 2], &[("original_description", &["heavy rain", "Wind"])]);
        write_items(&shard("pairs", 0), &[1, 1], &[("partner_rows", &["1", "0"])]);
        write_items(
            &folder.join("sounds/v4/test/held-out-00000.parquet"),
            &[1],
            &[("original_description", &["a test"])],
        );
        let root = folder.to_str().unwrap();
        let lists = folder.join("lists");
        let arguments = ["list-copies", "--input", root, "--output", root, "--lists", lists.to_str().unwrap()];
        run_arguments(&[&arguments, ["pairs/v4", "sounds/v4"].as_slice()].concat());
        let list = lists.join("columns/sounds/v4/train/all-00000.parquet");
        assert_eq!(read_items(&list, "original_descriptions"), ["heavy rain", ""]);
        let cuts = read_cuts(&[lists.join("copies.tsv")]).unwrap();
        assert_eq!(cuts.len(), 1);
        assert_eq!(cuts["sounds/v4/train/all-00001.parquet"].keys().collect::<Vec<_>>(), [&1]);
    }
}
