//! Adds `item` and `source` to every shard that can enter a batch, and withholds the listed rows on
//! the way.
//!
//! File: scripts/tools/rewrite_bucket_shards.rs
//! Author: Ash Vardanian
//! Date: December 27, 2026

mod identities_additions;
mod identities_append;
mod identities_captions;
mod identities_name;
mod identities_rename;
mod identities_store;
mod identities_withhold;

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::fs::{File, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::{Instant, SystemTime};

use anyhow::{Context, Result, bail, ensure};
use arrow::array::{BooleanArray, RecordBatch, RecordBatchOptions};
use arrow::compute::filter_record_batch;
use arrow::datatypes::Schema;
use aws_sdk_s3::primitives::{DateTime, DateTimeFormat};
use clap::Parser;
use corpus_tools::rows::{name_rows_of, printed_columns};
use corpus_tools::shards;
use parquet::arrow::ProjectionMask;
use parquet::arrow::arrow_reader::{ArrowReaderMetadata, ArrowReaderOptions, ParquetRecordBatchReaderBuilder};
use parquet::file::metadata::ParquetMetaDataReader;
use rayon::prelude::*;

use crate::identities_additions::{Added, Additions, Counts, Refused, TRANSLATORS};
use crate::identities_captions::{Captions, Edits, Listed};
use crate::identities_name::{Kind, Names};
use crate::identities_rename::Renamed;
use crate::identities_store::{Object, Pieces, Store, Stored};
use crate::identities_withhold::{Cut, Cuts};

/// Objects up to this size are read whole, in one request.
const WHOLE: u64 = 16 << 20;
/// Read first from the end of a larger object; a longer footer is read again.
const FOOTER: u64 = 1 << 20;

/// Adds `item` and `source` to every shard that can enter a batch, and withholds the listed rows on
/// the way.
#[derive(Parser)]
struct Arguments {
    /// The bucket whose shards are replaced in place.
    #[arg(long, conflicts_with = "input", required_unless_present_any = ["input", "shard"])]
    bucket: Option<String>,
    #[arg(long, default_value = "eu-north-1")]
    region: String,
    /// A folder laid out like the bucket, which is only read.
    #[arg(long, requires = "output")]
    input: Option<PathBuf>,
    /// Where the shards of `--input` are written.
    #[arg(long)]
    output: Option<PathBuf>,
    /// One shard that is in no corpus yet, replaced where it is.
    #[arg(long, conflicts_with_all = ["bucket", "input", "cuts", "captions", "new_captions", "character_references", "state", "prefixes"])]
    shard: Option<PathBuf>,
    /// Lists of rows to withhold: tab-separated, with the columns `shard`, `row` and `row_sha256`.
    #[arg(long, num_args = 1..)]
    cuts: Vec<PathBuf>,
    /// Lists of captions to remove, each with its language, from rows that stay: as `--cuts`, with
    /// the columns `model`, `language` and `text` besides.
    #[arg(long, num_args = 1..)]
    captions: Vec<PathBuf>,
    /// Lists of new translations by `translategemma27b`, each written in place of all that its row
    /// has in that language: Parquet, with the columns `shard`, `row`, `key`, `row_sha256`,
    /// `model`, `language` and `text`. A shard without that translator's columns gets them.
    #[arg(long, num_args = 1.., conflicts_with_all = ["cuts", "character_references"])]
    new_captions: Vec<PathBuf>,
    /// Reads HTML character references, as `&#39;`, in the captions of pictures, films and sounds,
    /// and in the columns given with a prefix. A row that is named by such a text gets a new name.
    #[arg(long)]
    character_references: bool,
    /// The column that names a text row, where the usual ones are not meant.
    #[arg(long)]
    text: Option<String>,
    /// Keeps the journal, whose shards a rerun skips, and the old footers. An extended shard is its
    /// old self again once it is cut to the old size less its footer's, and that footer follows.
    #[arg(long, required_unless_present = "shard")]
    state: Option<PathBuf>,
    /// Shards handled at once.
    #[arg(long, default_value_t = 16)]
    jobs: usize,
    /// Prints what would be done and writes nothing to the store. It reads footers, and the
    /// captions that may change.
    #[arg(long)]
    dry_run: bool,
    /// Datasets, releases or shards; everything without one. Texts are read in the columns that
    /// follow a colon, as in `gooaq/v1:question,answer`.
    #[arg(value_parser = read_prefix)]
    prefixes: Vec<(String, Vec<String>)>,
}

fn read_prefix(argument: &str) -> Result<(String, Vec<String>)> {
    let Some((prefix, columns)) = argument.split_once(':') else { return Ok((argument.into(), Vec::new())) };
    ensure!(columns.split(',').all(|name| !name.is_empty()), "a column has no name");
    Ok((prefix.into(), columns.split(',').map(String::from).collect()))
}

struct Pass {
    store: Store,
    cuts: Cuts,
    captions: Captions,
    additions: Additions,
    reads_references: bool,
    /// The start of the keys, and the columns of texts to read under it.
    prefixes: Vec<(String, Vec<String>)>,
    renamed: Renamed,
    text: Option<String>,
    state: PathBuf,
    dry_run: bool,
    /// The ETag that each finished object had, by its key.
    finished: HashMap<String, String>,
    journal: Mutex<File>,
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
    extended: usize,
    renamed: usize,
    old_bytes: u64,
    new_bytes: u64,
    sent: u64,
}

impl std::ops::AddAssign for Total {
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
        self.extended += more.extended;
        self.renamed += more.renamed;
        self.old_bytes += more.old_bytes;
        self.new_bytes += more.new_bytes;
        self.sent += more.sent;
    }
}

/// Frozen tests are compared by checksum, and nothing reads the rows withheld earlier.
fn can_enter_a_batch(key: &str) -> bool {
    let parts: Vec<_> = key.split('/').collect();
    let [_, _, "train" | "test", file] = parts[..] else { return false };
    file.ends_with(".parquet") && !file.starts_with("frozen") && !file.starts_with("excluded")
}

impl Pass {
    fn list_shards(&self) -> Result<Vec<Object>> {
        let mut shards = BTreeMap::new();
        for (prefix, _) in &self.prefixes {
            let objects = self.store.list(prefix)?.into_iter().filter(|object| can_enter_a_batch(&object.key));
            shards.extend(objects.map(|object| (object.key.clone(), object)));
        }
        Ok(shards.into_values().collect())
    }

    fn read_footer(&self, object: &Object) -> Result<(Pieces, ArrowReaderMetadata, u64)> {
        let mut length = if object.size <= WHOLE { object.size } else { FOOTER };
        ensure!(length >= 12, "it is no Parquet file");
        loop {
            let start = object.size - length.min(object.size);
            let pieces = self.store.read(object, std::slice::from_ref(&(start..object.size)))?;
            let end = parquet::file::reader::ChunkReader::get_bytes(&pieces, object.size - 8, 8)?;
            let footer = u64::from(u32::from_le_bytes(end[..4].try_into()?)) + 8;
            ensure!(&end[4..] == b"PAR1" && footer <= object.size, "it is no Parquet file");
            if footer > object.size - start {
                length = footer;
                continue;
            }
            let options = ArrowReaderOptions::new().with_encoding_stats_as_mask(false);
            let metadata = ParquetMetaDataReader::new()
                .with_metadata_options(Some(options.metadata_options().clone()))
                .parse_and_finish(&pieces)?;
            let metadata = ArrowReaderMetadata::try_new(metadata.into(), ArrowReaderOptions::new())?;
            return Ok((pieces, metadata, object.size - footer));
        }
    }

    /// Reads these columns of these row groups, unless the object was read whole.
    fn read_columns(
        &self,
        object: &Object,
        pieces: Pieces,
        old: &ArrowReaderMetadata,
        mask: &ProjectionMask,
        groups: &[usize],
    ) -> Result<Pieces> {
        if pieces.parts[0].0 == 0 {
            return Ok(pieces);
        }
        let chunks = groups.iter().flat_map(|&group| old.metadata().row_group(group).columns().iter().enumerate());
        let ranges = chunks.filter(|(at, _)| mask.leaf_included(*at)).map(|(_, chunk)| chunk.byte_range());
        self.store.read(object, &ranges.map(|(start, length)| start..start + length).collect::<Vec<_>>())
    }

    /// Reads the row groups with these rows, once each row is found to have the listed fingerprint,
    /// and the listed key if there is one.
    fn read_listed(
        &self,
        object: &Object,
        pieces: Pieces,
        old: &ArrowReaderMetadata,
        listed: &BTreeMap<usize, (Option<&str>, &str)>,
    ) -> Result<BTreeMap<usize, RecordBatch>> {
        let groups = identities_append::groups(old.metadata());
        let end = groups.last().map_or(0, |rows| rows.end);
        ensure!(listed.keys().all(|&row| row < end), "a listed caption is past its last row");
        let is_edited = |group: &usize| listed.range(groups[*group].clone()).next().is_some();
        let edited: Vec<_> = (0..groups.len()).filter(is_edited).collect();
        let mask = printed_columns(old.schema(), old.parquet_schema());
        let pieces = self.read_columns(object, pieces, old, &mask, &edited)?;

        let builder = ParquetRecordBatchReaderBuilder::new_with_metadata(pieces.clone(), old.clone());
        let names = name_rows_of(builder, &listed.keys().copied().collect::<Vec<_>>())?;
        for (row, (key, fingerprint)) in listed {
            let found = &names[row];
            let key = key.unwrap_or(&found.key);
            ensure!(found.key == key, "row {row} is {} now, and {key} in the list", found.key);
            let found = &found.fingerprint;
            ensure!(found == fingerprint, "row {row} is {found} now, and {fingerprint} in the list");
        }
        edited.into_iter().map(|group| Ok((group, read_group(&pieces, old, &mask, group)?))).collect()
    }

    /// The columns without the listed captions.
    fn remove_captions(
        &self,
        object: &Object,
        pieces: Pieces,
        old: &ArrowReaderMetadata,
        listed: &BTreeMap<usize, Listed>,
    ) -> Result<Edits> {
        let groups = identities_append::groups(old.metadata());
        let rows = listed.iter().map(|(&row, listed)| (row, (None, listed.fingerprint.as_str()))).collect();
        let batches = self.read_listed(object, pieces, old, &rows)?;
        let edit = |(group, batch): (usize, RecordBatch)| {
            Ok((group, identities_captions::remove(&batch, groups[group].start, listed)?))
        };
        batches.into_iter().map(edit).collect()
    }

    /// Writes the new texts into the captions that stay. If the shard gains columns, every row
    /// group gets them.
    fn add_captions(
        &self,
        object: &Object,
        pieces: Pieces,
        old: &ArrowReaderMetadata,
        added: &BTreeMap<usize, Added>,
        gains: bool,
        edits: &mut Edits,
    ) -> Result<Counts> {
        let rows = added.iter().map(|(&row, added)| (row, (Some(added.key.as_str()), added.fingerprint.as_str())));
        let mut batches = self.read_listed(object, pieces, old, &rows.collect())?;
        let mut counts = Counts { gained: gains as usize, ..Default::default() };
        for (group, rows) in identities_append::groups(old.metadata()).into_iter().enumerate() {
            let batch = match (batches.remove(&group), edits.get(&group)) {
                (Some(batch), Some(changed)) => identities_captions::replace(&batch, changed)?,
                (Some(batch), None) => batch,
                (None, _) if gains => RecordBatch::try_new_with_options(
                    Arc::new(Schema::empty()),
                    Vec::new(),
                    &RecordBatchOptions::new().with_row_count(Some(rows.len())),
                )?,
                (None, _) => continue,
            };
            let (mut changed, more) = identities_additions::add(&batch, rows.start, added)?;
            counts += more;
            if let Some(removed) = edits.get(&group) {
                changed = identities_captions::merge(removed, &changed)?;
            }
            edits.insert(group, changed);
        }
        Ok(counts)
    }

    /// Reads the character references in the texts that stay, and returns how many had some.
    fn read_references(
        &self,
        object: &Object,
        pieces: Pieces,
        old: &ArrowReaderMetadata,
        cut: Option<&BTreeMap<usize, String>>,
        edits: &mut Edits,
    ) -> Result<usize> {
        let groups = identities_append::groups(old.metadata());
        let roots = match self.given_columns(&object.key) {
            Some(columns) => columns.iter().map(|name| old.schema().index_of(name)).collect::<Result<Vec<_>, _>>()?,
            None => {
                let kind = Kind::of(old.schema(), self.text.as_deref())?;
                let is_text = matches!(kind, Kind::Text(_) | Kind::Translation);
                ensure!(
                    !is_text,
                    "its texts are read only in columns that are given, as in `gooaq/v1:question,answer`"
                );
                let fields = old.schema().fields().iter().enumerate();
                fields.filter(|(_, field)| identities_captions::is_caption_column(field)).map(|(at, _)| at).collect()
            }
        };
        let mask = ProjectionMask::roots(old.parquet_schema(), roots);
        let pieces = self.read_columns(object, pieces, old, &mask, &(0..groups.len()).collect::<Vec<_>>())?;
        let mut count = 0;
        for (group, rows) in groups.into_iter().enumerate() {
            let mut batch = read_group(&pieces, old, &mask, group)?;
            if let Some(changed) = edits.get(&group) {
                batch = identities_captions::replace(&batch, changed)?;
            }
            let kept: BooleanArray = rows.map(|row| Some(!cut.is_some_and(|cut| cut.contains_key(&row)))).collect();
            let kept_count = identities_captions::read_references(&filter_record_batch(&batch, &kept)?)?.1;
            if kept_count > 0 {
                let (read, _) = identities_captions::read_references(&batch)?;
                let edit = match edits.get(&group) {
                    Some(changed) => identities_captions::merge(changed, &read)?,
                    None => read,
                };
                edits.insert(group, edit);
                count += kept_count;
            }
        }
        Ok(count)
    }

    /// Reads the columns that name the rows.
    fn name_rows(&self, object: &Object, kind: &Kind, pieces: Pieces, old: &ArrowReaderMetadata) -> Result<Names> {
        let schema = old.schema();
        let roots: Vec<_> = kind.columns().iter().map(|name| schema.index_of(name)).collect::<Result<_, _>>()?;
        let mask = ProjectionMask::roots(old.parquet_schema(), roots);
        let groups: Vec<_> = (0..old.metadata().num_row_groups()).collect();
        let pieces = self.read_columns(object, pieces, old, &mask, &groups)?;
        let mut names = Names::default();
        for batch in
            ParquetRecordBatchReaderBuilder::new_with_metadata(pieces, old.clone()).with_projection(mask).build()?
        {
            kind.name(&batch?, &mut names)?;
        }
        let rows = old.metadata().file_metadata().num_rows() as usize;
        ensure!(names.items.len() == rows, "{} of {rows} rows are named", names.items.len());
        Ok(names)
    }

    fn write_journal(
        &self,
        key: &str,
        kind: &str,
        [rows, withheld, captions, references, names, added]: [usize; 6],
        old: Option<&Object>,
        new: &Stored,
    ) -> Result<()> {
        let now = DateTime::from(SystemTime::now()).fmt(DateTimeFormat::DateTime)?;
        let (old_size, old_etag) = old.map_or((0, "-"), |old| (old.size, old.etag.as_str()));
        let line = format!(
            "{now}\t{key}\t{kind}\t{rows}\t{withheld}\t{old_size}\t{old_etag}\t{}\t{}\t{}\t{}\t{captions}\t{references}\t{names}\t{added}\n",
            new.size, new.etag, new.checksum, new.sent
        );
        let mut journal = self.journal.lock().unwrap();
        journal.write_all(line.as_bytes())?;
        Ok(journal.sync_data()?)
    }

    fn handle(&self, object: &Object) -> Result<(String, Total)> {
        let key = &object.key;
        let mut total = Total { shards: 1, old_bytes: object.size, new_bytes: object.size, ..Default::default() };
        if self.finished.get(key) == Some(&object.etag) {
            return Ok(("finished before".into(), Total { skipped: 1, ..total }));
        }
        let (pieces, old, body) = self.read_footer(object)?;
        let mut target = identities_append::target(&old)?;
        let (cut, listed, added) = (self.cuts.get(key), self.captions.get(key), self.additions.get(key));
        let rows = old.metadata().file_metadata().num_rows() as usize;
        total.rows = rows;
        if !target.adds && cut.is_none() && listed.is_none() && added.is_none() && !self.reads_references {
            return Ok(("has both columns".into(), Total { skipped: 1, ..total }));
        }
        let kind = match target.adds {
            true => Kind::of(old.schema(), self.text.as_deref())?.to_string(),
            false => "named before".into(),
        };
        total.withheld = cut.map_or(0, |cut| cut.len());
        let mut edits = match listed {
            Some(listed) => self.remove_captions(object, pieces.clone(), &old, listed)?,
            None => Edits::new(),
        };
        for (_, row) in listed.into_iter().flatten().filter(|(row, _)| !cut.is_some_and(|cut| cut.contains_key(row))) {
            total.edited += 1;
            total.captions += row.captions.len();
        }
        if let Some(added) = added {
            ensure!(!target.adds, "its rows have no names yet");
            let columns = identities_additions::columns(TRANSLATORS[0]);
            let gains = columns.iter().all(|name| old.schema().column_with_name(name).is_none());
            total.added = self.add_captions(object, pieces.clone(), &old, added, gains, &mut edits)?;
            if gains {
                let fields = columns.iter().map(|name| identities_additions::list_field(name)).collect();
                target = identities_append::target_with(&old, fields)?;
            }
        }
        if self.reads_references {
            total.references = self.read_references(object, pieces.clone(), &old, cut, &mut edits)?;
            total.names = self.rename(object, pieces.clone(), &old, cut, &mut edits)?;
        }
        if !target.adds && cut.is_none() && edits.is_empty() {
            return Ok(("nothing to change".into(), Total { skipped: 1, ..total }));
        }
        let drops = target.kept.len() < old.schema().fields().len();
        let extends = cut.is_none() && !drops;
        total.extended = extends as usize;
        total.renamed = target.renames as usize;
        if self.dry_run {
            return Ok((kind, total));
        }

        let footer = pieces.parts[0].1.slice((body - pieces.parts[0].0) as usize..);
        identities_store::write_whole(&self.state.join("footers").join(format!("{key}.footer")), &footer)?;
        let named = match target.adds {
            true => self.name_rows(object, &Kind::of(old.schema(), self.text.as_deref())?, pieces, &old)?,
            false => Names::default(),
        };
        let stored = if extends {
            let tail = identities_append::tail(old.metadata(), &target, &named, &edits, body)?;
            let size = body + tail.len() as u64;
            identities_append::check(Pieces { size, parts: vec![(body, tail.clone())] }, &named, &edits, rows)?;
            let stored = self.store.extend(object, body, tail.clone())?;
            self.store.verify(key, &stored, &tail)?;
            stored
        } else {
            self.rewrite(object, &old, &target, named, cut.unwrap_or(&BTreeMap::new()), &edits)?
        };
        let counts =
            [rows - total.withheld, total.withheld, total.captions, total.references, total.names, total.added.texts];
        self.write_journal(key, &kind, counts, Some(object), &stored)?;
        Ok((kind, Total { new_bytes: stored.size, sent: stored.sent, ..total }))
    }

    fn rewrite(
        &self,
        object: &Object,
        old: &ArrowReaderMetadata,
        target: &identities_append::Target,
        names: Names,
        rows: &BTreeMap<usize, String>,
        edits: &Edits,
    ) -> Result<Stored> {
        let folder = tempfile::tempdir_in(&self.state)?;
        let fetch = |object: &Object, name: &str| -> Result<PathBuf> {
            let path = folder.path().join(name);
            let pieces = self.store.read(object, std::slice::from_ref(&(0..object.size)))?;
            identities_store::write_whole(&path, &pieces.parts[0].1)?;
            Ok(path)
        };
        let path = fetch(object, "old.parquet")?;
        let cut = Cut { path: &path, bytes: identities_store::map(&path)?, old, rows, edits };
        cut.check_rows()?;
        let new = folder.path().join("new.parquet");
        let withheld = cut.write(target, &names, File::create(&new)?)?;
        let new = identities_store::map(&new)?;
        if target.adds {
            let names = identities_withhold::keep(names, rows);
            let pieces = Pieces { size: new.len() as u64, parts: vec![(0, new.clone())] };
            identities_append::check(pieces, &names, &Edits::new(), names.items.len())?;
        }

        // The record goes first: a pass that stops here has copied rows, and not yet lost any
        if !rows.is_empty() {
            self.write_record(object, &fetch, &withheld, rows)?;
        }
        let stored = self.store.put(&object.key, new.clone(), Some(object))?;
        self.store.verify(&object.key, &stored, &new.slice(new.len() - new.len().min(1 << 20)..))?;
        Ok(stored)
    }

    /// Adds the rows to those withheld from the shard before.
    fn write_record(
        &self,
        object: &Object,
        fetch: &dyn Fn(&Object, &str) -> Result<PathBuf>,
        withheld: &RecordBatch,
        rows: &BTreeMap<usize, String>,
    ) -> Result<()> {
        let record_key = identities_withhold::record_key(&object.key)?;
        let known = self.store.find(&record_key)?;
        let known_path = known.as_ref().map(|known| fetch(known, "record.parquet")).transpose()?;
        let known_file =
            known_path.as_ref().map(|path| anyhow::Ok((path.as_path(), identities_store::map(path)?))).transpose()?;
        if let Some(record) = identities_withhold::record(withheld, rows.values().cloned(), known_file)? {
            let stored = self.store.put(&record_key, record.clone(), known.as_ref())?;
            self.store.verify(&record_key, &stored, &record)?;
            self.write_journal(&record_key, "withheld", [0, rows.len(), 0, 0, 0, 0], known.as_ref(), &stored)?;
        }
        Ok(())
    }
}

/// These columns of a whole row group.
fn read_group(pieces: &Pieces, old: &ArrowReaderMetadata, mask: &ProjectionMask, group: usize) -> Result<RecordBatch> {
    let reader = ParquetRecordBatchReaderBuilder::new_with_metadata(pieces.clone(), old.clone());
    let rows = old.metadata().row_group(group).num_rows() as usize;
    let mut reader = reader.with_projection(mask.clone()).with_row_groups(vec![group]).with_batch_size(rows).build()?;
    let batch = reader.next().context("a row group is empty")??;
    ensure!(batch.num_rows() == rows, "a row group reads short");
    Ok(batch)
}

fn set_of(key: &str) -> String {
    key.split('/').take(3).collect::<Vec<_>>().join("/")
}

/// What the new captions change in each set.
fn print_additions(table: &BTreeMap<(String, String), Total>, refused: &[Refused]) {
    let mut sets = BTreeMap::<String, (Counts, [usize; 2])>::new();
    for ((set, _), total) in table {
        sets.entry(set.clone()).or_default().0 += total.added;
    }
    for text in refused {
        sets.entry(set_of(&text.shard)).or_default().1[(text.reason == "reference") as usize] += 1;
    }
    println!(
        "set\trows touched\tcaptions added\tof them in a new language\t{} replaced\tshards that gain columns\trefused by script\trefused by reference",
        TRANSLATORS.join(" replaced\t")
    );
    let mut all = (Counts::default(), [0; 2]);
    let line = |set: &str, (counts, [script, reference]): &(Counts, [usize; 2])| {
        let Counts { rows, texts, new_languages, replaced: [first, second, third], gained } = counts;
        println!(
            "{set}\t{rows}\t{texts}\t{new_languages}\t{first}\t{second}\t{third}\t{gained}\t{script}\t{reference}"
        );
    };
    for (set, counts) in &sets {
        line(set, counts);
        all.0 += counts.0;
        all.1 = [all.1[0] + counts.1[0], all.1[1] + counts.1[1]];
    }
    line("all", &all);
}

fn read_finished(path: &Path) -> Result<HashMap<String, String>> {
    let text = if path.exists() { std::fs::read_to_string(path)? } else { String::new() };
    let entry = |line: &str| {
        let fields: Vec<_> = line.split('\t').collect();
        Some((fields.get(1)?.to_string(), fields.get(8)?.to_string()))
    };
    Ok(text.lines().filter_map(entry).collect())
}

/// Replaces the shard with its named self, and keeps neither a journal nor the old footer.
fn name_shard(path: &Path, text: Option<String>) -> Result<()> {
    let folder = path.parent().context("no folder")?;
    let scratch = tempfile::tempdir()?;
    let pass = Pass {
        store: Store::Folder { input: folder.into(), output: folder.into() },
        cuts: Cuts::new(),
        captions: Captions::new(),
        additions: Additions::new(),
        reads_references: false,
        prefixes: Vec::new(),
        renamed: Renamed::new(),
        text,
        state: scratch.path().into(),
        dry_run: false,
        finished: HashMap::new(),
        journal: Mutex::new(File::create(scratch.path().join("journal.tsv"))?),
    };
    let key = path.file_name().and_then(|name| name.to_str()).context("no name")?.to_string();
    let (kind, total) = pass.handle(&Object { key, size: path.metadata()?.len(), etag: String::new() })?;
    println!("{}: {} rows, {kind}, peak memory {}", path.display(), total.rows, shards::peak_memory()?);
    Ok(())
}

fn main() -> Result<()> {
    let arguments = Arguments::parse();
    let start = Instant::now();
    if let Some(shard) = &arguments.shard {
        return name_shard(shard, arguments.text);
    }
    let store = match (arguments.bucket, arguments.input, arguments.output) {
        (Some(name), None, None) => Store::bucket(name, arguments.region)?,
        (None, Some(input), Some(output)) => Store::Folder { input, output },
        _ => bail!("give a bucket, or an input and an output folder"),
    };
    let state = arguments.state.context("give a folder for the state")?;
    std::fs::create_dir_all(&state)?;
    let journal = state.join("journal.tsv");
    let mut pass = Pass {
        store,
        cuts: identities_withhold::read_cuts(&arguments.cuts)?,
        captions: identities_captions::read_captions(&arguments.captions)?,
        additions: identities_additions::read_additions(&arguments.new_captions)?,
        reads_references: arguments.character_references,
        prefixes: if arguments.prefixes.is_empty() { vec![Default::default()] } else { arguments.prefixes },
        renamed: Renamed::new(),
        text: arguments.text,
        finished: read_finished(&journal)?,
        journal: Mutex::new(OpenOptions::new().create(true).append(true).open(&journal)?),
        state,
        dry_run: arguments.dry_run,
    };
    let has_columns = pass.prefixes.iter().any(|(_, columns)| !columns.is_empty());
    ensure!(pass.reads_references || !has_columns, "columns are given to read with `--character-references`");
    let shards = pass.list_shards()?;
    // A list may name shards outside this pass, but those that it covers have to be there
    let is_covered = |key: &&String| pass.prefixes.iter().any(|(prefix, _)| key.starts_with(prefix));
    let listed = pass.cuts.keys().chain(pass.captions.keys()).chain(pass.additions.keys()).filter(is_covered);
    let unknown: Vec<_> = listed.filter(|key| !shards.iter().any(|shard| &shard.key == *key)).collect();
    if !unknown.is_empty() {
        bail!("the lists name {} shards that are not there, such as {}", unknown.len(), unknown[0]);
    }

    let pool = rayon::ThreadPoolBuilder::new().num_threads(arguments.jobs).build()?;
    pass.additions.retain(|key, _| is_covered(&key));
    let refused_texts = pool.install(|| identities_additions::refuse(&mut pass.additions));
    if !arguments.new_captions.is_empty() {
        identities_additions::write_refused(&refused_texts, &pass.state.join("refused.tsv"))?;
    }
    if has_columns {
        pass.renamed = pool.install(|| pass.find_renamed(&shards))?;
    }
    let handled: Vec<_> = pool.install(|| {
        let handle = |object: &Object| {
            let done = pass.handle(object);
            if let Err(error) = &done {
                eprintln!("refused {}: {error:#}", object.key);
            }
            (object.key.clone(), done)
        };
        shards.par_iter().with_max_len(1).map(handle).collect()
    });

    let mut table: BTreeMap<(String, String), Total> = BTreeMap::new();
    let mut renamed = BTreeSet::new();
    let (mut all, mut refused) = (Total::default(), 0);
    if !pass.captions.is_empty() || pass.reads_references || !pass.additions.is_empty() {
        println!("shard\trows edited\tcaptions removed\ttexts read\trows renamed\tcaptions added");
    }
    for (key, done) in handled {
        let set = set_of(&key);
        match done {
            Ok((kind, total)) => {
                let counts = [total.edited, total.captions, total.references, total.names, total.added.texts];
                if counts != [0; 5] {
                    println!("{key}\t{}", counts.map(|count| count.to_string()).join("\t"));
                }
                all += total;
                if total.renamed > 0 {
                    renamed.insert(set.clone());
                }
                *table.entry((set, kind)).or_default() += total;
            }
            Err(_) => refused += 1,
        }
    }
    println!(
        "set\tkind\tshards\tskipped\trows\twithheld\tedited\tcaptions\treferences\tnames\textended\trenamed\told bytes\tnew bytes\tsent bytes"
    );
    let line = |set: &str, kind: &str, total: &Total| {
        let Total {
            shards,
            skipped,
            rows,
            withheld,
            edited,
            captions,
            references,
            names,
            extended,
            renamed,
            old_bytes,
            new_bytes,
            sent,
            ..
        } = total;
        println!(
            "{set}\t{kind}\t{shards}\t{skipped}\t{rows}\t{withheld}\t{edited}\t{captions}\t{references}\t{names}\t{extended}\t{renamed}\t{old_bytes}\t{new_bytes}\t{sent}"
        );
    };
    table.iter().for_each(|((set, kind), total)| line(set, kind, total));
    line("all", "", &all);
    if !arguments.new_captions.is_empty() {
        print_additions(&table, &refused_texts);
    }
    println!("source becomes corpus in {}: {}", renamed.len(), Vec::from_iter(renamed).join(" "));
    let seconds = start.elapsed().as_secs_f64();
    eprintln!(
        "{} rows in {seconds:.1} s, {:.0} rows a second, {refused} shards refused, peak memory {}",
        all.rows,
        all.rows as f64 / seconds,
        shards::peak_memory()?
    );
    ensure!(refused == 0, "{refused} shards were refused");
    if has_columns && !pass.dry_run {
        pass.store = pass.store.written();
        pool.install(|| pass.check_renamed(&pass.list_shards()?))?;
    }
    Ok(())
}
