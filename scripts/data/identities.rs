//! Adds `item` and `source` to every shard that can enter a batch, and withholds the listed rows on
//! the way.
//!
//! File: scripts/data/identities.rs
//! Author: Ash Vardanian
//! Date: December 27, 2026

mod identities_append;
mod identities_name;
mod identities_store;
mod identities_withhold;

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::fs::{File, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::time::{Instant, SystemTime};

use anyhow::{Context, Result, bail, ensure};
use arrow::array::RecordBatch;
use aws_sdk_s3::primitives::{DateTime, DateTimeFormat};
use clap::Parser;
use corpus_tools::shards;
use parquet::arrow::ProjectionMask;
use parquet::arrow::arrow_reader::{ArrowReaderMetadata, ArrowReaderOptions, ParquetRecordBatchReaderBuilder};
use parquet::file::metadata::ParquetMetaDataReader;
use rayon::prelude::*;

use crate::identities_name::{Kind, Names};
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
    #[arg(long, conflicts_with_all = ["bucket", "input", "cuts", "state", "prefixes"])]
    shard: Option<PathBuf>,
    /// Lists of rows to withhold: tab-separated, with the columns `shard`, `row` and `row_sha256`.
    #[arg(long, num_args = 1..)]
    cuts: Vec<PathBuf>,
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
    /// Reads footers only, prints what would be done and writes nothing to the store.
    #[arg(long)]
    dry_run: bool,
    /// Datasets, releases or shards; everything without one.
    prefixes: Vec<String>,
}

struct Pass {
    store: Store,
    cuts: Cuts,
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

    /// Reads the columns that name the rows, unless the object was read whole.
    fn name_rows(&self, object: &Object, kind: &Kind, pieces: Pieces, old: &ArrowReaderMetadata) -> Result<Names> {
        let schema = old.schema();
        let roots: Vec<_> = kind.columns().iter().map(|name| schema.index_of(name)).collect::<Result<_, _>>()?;
        let mask = ProjectionMask::roots(old.parquet_schema(), roots);
        let pieces = if pieces.parts[0].0 == 0 {
            pieces
        } else {
            let chunks = old.metadata().row_groups().iter().flat_map(|group| group.columns().iter().enumerate());
            let ranges = chunks.filter(|(at, _)| mask.leaf_included(*at)).map(|(_, chunk)| chunk.byte_range());
            self.store.read(object, &ranges.map(|(start, length)| start..start + length).collect::<Vec<_>>())?
        };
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
        rows: usize,
        withheld: usize,
        old: Option<&Object>,
        new: &Stored,
    ) -> Result<()> {
        let now = DateTime::from(SystemTime::now()).fmt(DateTimeFormat::DateTime)?;
        let (old_size, old_etag) = old.map_or((0, "-"), |old| (old.size, old.etag.as_str()));
        let line = format!(
            "{now}\t{key}\t{kind}\t{rows}\t{withheld}\t{old_size}\t{old_etag}\t{}\t{}\t{}\t{}\n",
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
        let target = identities_append::target(&old)?;
        let cut = self.cuts.get(key);
        let rows = old.metadata().file_metadata().num_rows() as usize;
        total.rows = rows;
        if target.is_none() && cut.is_none() {
            return Ok(("has both columns".into(), Total { skipped: 1, ..total }));
        }
        let kind = match &target {
            Some(_) => Kind::of(old.schema(), self.text.as_deref())?.to_string(),
            None => "named before".into(),
        };
        total.withheld = cut.map_or(0, |cut| cut.len());
        let drops = target.as_ref().is_some_and(|target| target.kept.len() < old.schema().fields().len());
        let extends = cut.is_none() && !drops;
        total.extended = extends as usize;
        total.renamed = target.as_ref().is_some_and(|target| target.renames) as usize;
        if self.dry_run {
            return Ok((kind, total));
        }

        let footer = pieces.parts[0].1.slice((body - pieces.parts[0].0) as usize..);
        identities_store::write_whole(&self.state.join("footers").join(format!("{key}.footer")), &footer)?;
        let named = match &target {
            Some(_) => self.name_rows(object, &Kind::of(old.schema(), self.text.as_deref())?, pieces, &old)?,
            None => Names::default(),
        };
        let stored = match &target {
            Some(target) if extends => {
                let tail = identities_append::tail(old.metadata(), target, &named, body)?;
                let size = body + tail.len() as u64;
                identities_append::check(Pieces { size, parts: vec![(body, tail.clone())] }, &named, rows)?;
                let stored = self.store.extend(object, body, tail.clone())?;
                self.store.verify(key, &stored, &tail)?;
                stored
            }
            target => self.rewrite(object, &old, target.as_ref(), named, cut.unwrap_or(&BTreeMap::new()))?,
        };
        self.write_journal(key, &kind, rows - total.withheld, total.withheld, Some(object), &stored)?;
        Ok((kind, Total { new_bytes: stored.size, sent: stored.sent, ..total }))
    }

    fn rewrite(
        &self,
        object: &Object,
        old: &ArrowReaderMetadata,
        target: Option<&identities_append::Target>,
        names: Names,
        rows: &BTreeMap<usize, String>,
    ) -> Result<Stored> {
        let folder = tempfile::tempdir_in(&self.state)?;
        let fetch = |object: &Object, name: &str| -> Result<PathBuf> {
            let path = folder.path().join(name);
            let pieces = self.store.read(object, std::slice::from_ref(&(0..object.size)))?;
            identities_store::write_whole(&path, &pieces.parts[0].1)?;
            Ok(path)
        };
        let path = fetch(object, "old.parquet")?;
        let cut = Cut { path: &path, bytes: identities_store::map(&path)?, old, rows };
        cut.check_rows()?;
        let new = folder.path().join("new.parquet");
        let withheld = cut.write(target, &names, File::create(&new)?)?;
        let new = identities_store::map(&new)?;
        if target.is_some() {
            let names = identities_withhold::keep(names, rows);
            let pieces = Pieces { size: new.len() as u64, parts: vec![(0, new.clone())] };
            identities_append::check(pieces, &names, names.items.len())?;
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
            self.write_journal(&record_key, "withheld", 0, rows.len(), known.as_ref(), &stored)?;
        }
        Ok(())
    }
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
    let pass = Pass {
        store,
        cuts: identities_withhold::read_cuts(&arguments.cuts)?,
        text: arguments.text,
        finished: read_finished(&journal)?,
        journal: Mutex::new(OpenOptions::new().create(true).append(true).open(&journal)?),
        state,
        dry_run: arguments.dry_run,
    };
    let prefixes = if arguments.prefixes.is_empty() { vec![String::new()] } else { arguments.prefixes };
    let mut shards = BTreeMap::new();
    for prefix in &prefixes {
        let objects = pass.store.list(prefix)?.into_iter().filter(|object| can_enter_a_batch(&object.key));
        shards.extend(objects.map(|object| (object.key.clone(), object)));
    }
    let shards: Vec<_> = shards.into_values().collect();
    // A list that names a shard outside this pass is an error only when the pass covers everything
    let unknown: Vec<_> = pass.cuts.keys().filter(|key| !shards.iter().any(|shard| &shard.key == *key)).collect();
    if prefixes == [""] && !unknown.is_empty() {
        bail!("the lists name {} shards that are not there, such as {}", unknown.len(), unknown[0]);
    }

    let pool = rayon::ThreadPoolBuilder::new().num_threads(arguments.jobs).build()?;
    let handled: Vec<_> = pool.install(|| {
        let handle = |object: &Object| {
            let done = pass.handle(object);
            if let Err(error) = &done {
                eprintln!("refused {}: {error:#}", object.key);
            }
            (object.key.split('/').take(3).collect::<Vec<_>>().join("/"), done)
        };
        shards.par_iter().with_max_len(1).map(handle).collect()
    });

    let mut table: BTreeMap<(String, String), Total> = BTreeMap::new();
    let mut renamed = BTreeSet::new();
    let (mut all, mut refused) = (Total::default(), 0);
    for (set, done) in handled {
        match done {
            Ok((kind, total)) => {
                all += total;
                if total.renamed > 0 {
                    renamed.insert(set.clone());
                }
                *table.entry((set, kind)).or_default() += total;
            }
            Err(_) => refused += 1,
        }
    }
    println!("set\tkind\tshards\tskipped\trows\twithheld\textended\trenamed\told bytes\tnew bytes\tsent bytes");
    let line = |set: &str, kind: &str, total: &Total| {
        let Total { shards, skipped, rows, withheld, extended, renamed, old_bytes, new_bytes, sent } = total;
        println!(
            "{set}\t{kind}\t{shards}\t{skipped}\t{rows}\t{withheld}\t{extended}\t{renamed}\t{old_bytes}\t{new_bytes}\t{sent}"
        );
    };
    table.iter().for_each(|((set, kind), total)| line(set, kind, total));
    line("all", "", &all);
    println!("source becomes corpus in {}: {}", renamed.len(), Vec::from_iter(renamed).join(" "));
    let seconds = start.elapsed().as_secs_f64();
    eprintln!(
        "{} rows in {seconds:.1} s, {:.0} rows a second, {refused} shards refused, peak memory {}",
        all.rows,
        all.rows as f64 / seconds,
        shards::peak_memory()?
    );
    ensure!(refused == 0, "{refused} shards were refused");
    Ok(())
}
