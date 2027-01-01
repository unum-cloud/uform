//! Fetches the files of a source by ranges that a rerun resumes, names each file only once its
//! bytes are the ones the source names, and compares a shaped copy with its source by a sample.
//!
//! File: scripts/tools/fetch_downloads_by_ranges.rs
//! Author: Ash Vardanian
//! Date: July 5, 2026

use std::cmp::Ordering;
use std::collections::{BinaryHeap, HashSet};
use std::fmt::{self, Write as _};
use std::fs::{self, File, OpenOptions};
use std::io::{BufWriter, ErrorKind, Read, Write};
use std::num::NonZeroUsize;
use std::ops::Range;
use std::os::unix::fs::FileExt;
use std::path::{Component, Path, PathBuf};
use std::process::Command;
use std::sync::Arc;
use std::time::{Duration, Instant};

use anyhow::{Context, Result, bail, ensure};
use arrow::array::{Array, ArrayRef, AsArray, Int64Builder, RecordBatch, StringBuilder};
use arrow::compute::cast;
use arrow::datatypes::{DataType, Field, Schema};
use bytes::{Buf, Bytes};
use clap::{Args, Parser, Subcommand};
use corpus_tools::library::downloads_and_row_readers::{rank, repository_folder};
use corpus_tools::library::parquet_and_tar_shards;
use corpus_tools::library::text_columns_and_folding::{FoldTable, Folded};
use corpus_tools::library::worker_pools_and_footprint::{self, Footprint, try_fold};
use forkunion as fu;
use parquet::arrow::arrow_reader::{ArrowReaderMetadata, ParquetRecordBatchReaderBuilder};
use parquet::arrow::{ArrowWriter, ProjectionMask};
use parquet::errors::ParquetError;
use parquet::file::metadata::ParquetMetaDataReader;
use parquet::file::reader::{ChunkReader, Length};
use stringzilla as sz;

use corpus_tools::datasets::find_dataset;
use corpus_tools::library::downloads_and_row_readers::{
    AddressedFile, AddressedFiles, JpegFrame, JpegHeader, MediaKind, PictureShrinker, Reader, Source, WantedDetail,
};
use corpus_tools::library::parquet_and_tar_shards::TAR_BLOCK;

const HUB: &str = "https://huggingface.co";
/// Bytes one task fetches, and so the most a rerun fetches again of what a run left unfinished.
const RANGE: u64 = 64 << 20;
/// Bytes a worker receives, writes or hashes at a time.
const BUFFER: usize = 8 << 20;
/// Attempts in a row that receive nothing before a range is given up.
const ATTEMPTS: u32 = 8;
const FIRST_WAIT: Duration = Duration::from_millis(500);
const LAST_WAIT: Duration = Duration::from_secs(60);
/// How long a host may take to accept a connection: a dead one costs every address this much.
const CONNECT_WAIT: Duration = Duration::from_secs(30);

#[derive(Parser)]
#[command(about = "Fetches source files by ranges a rerun resumes, and names each only once its SHA-256 is right")]
struct Arguments {
    #[command(subcommand)]
    verb: Verb,
    /// Workers, each with a connection of its own; by default one per core the process may run on
    #[arg(long, global = true)]
    threads: Option<NonZeroUsize>,
    /// Bytes per second that all workers receive together, as `200M`; unlimited by default
    #[arg(long, global = true, value_parser = parse_rate)]
    rate: Option<u64>,
}

#[derive(Subcommand)]
enum Verb {
    /// Fetches the sources that a `datasets/*.rs` file names
    Source(Named),
    /// Fetches the files of a hub dataset at a revision into `<output>/<owner>--<name>`
    Hub(Hub),
    /// Fetches the file at a plain address into `<output>`
    Url(Url),
    /// Draws row groups of the Parquet files of a hub dataset, and writes one column of them into
    /// `<output>/<owner>--<name>`, each file's under the file's path
    Rows(Rows),
    /// Compares drawn rows of a shaped copy with their source, and fails above 1% damaged
    Sample(Sample),
}

#[derive(Args)]
struct Named {
    name: String,
    /// The folder of sources: a hub dataset lands in `<owner>--<name>`, a file in its own folder
    #[arg(long)]
    output: PathBuf,
    /// Takes only the first this many of the matching files, in the order of their paths
    #[arg(long)]
    files: Option<usize>,
    /// Takes only about this many of the addresses a dataset lists, spread evenly over the list
    #[arg(long)]
    addresses: Option<NonZeroUsize>,
    /// Stops an address list once this run has fetched about this many bytes, as `80G`; a rerun
    /// goes on from there
    #[arg(long, value_parser = parse_rate)]
    bytes: Option<u64>,
    /// Connections an address list is read on at once, each a thread that sleeps on its socket;
    /// `--threads` stays the workers that hash and write the files of the other sources
    #[arg(long, default_value = "256")]
    connections: NonZeroUsize,
    /// Asks again for the addresses of an address list that failed in an earlier run; few of
    /// them answer later, so a rerun leaves them out by default
    #[arg(long)]
    failed_again: bool,
}

#[derive(Args)]
struct Hub {
    /// The dataset, as `<owner>/<name>`
    repository: String,
    #[arg(long, default_value = "main")]
    revision: String,
    /// Globs of the paths to take; one after `!` leaves paths out
    #[arg(long, value_delimiter = ',', default_value = "*")]
    patterns: Vec<String>,
    /// Takes only the first this many of the matching files, in the order of their paths
    #[arg(long)]
    files: Option<usize>,
    /// Takes matching files in an order drawn by the hash of their paths, until they hold this many
    /// bytes, as `1500M`
    #[arg(long, value_parser = parse_rate, conflicts_with = "files")]
    bytes: Option<u64>,
    /// The folder of sources
    #[arg(long)]
    output: PathBuf,
}

impl Hub {
    fn taken(&self) -> Taken {
        match (self.files, self.bytes) {
            (_, Some(bytes)) => Taken::Drawn(bytes),
            (Some(files), None) => Taken::First(files),
            (None, None) => Taken::All,
        }
    }
}

/// Which of the matching files of a repository are fetched.
#[derive(Clone, Copy)]
enum Taken {
    All,
    /// The first this many, in the order of their paths.
    First(usize),
    /// Files in an order drawn by the hash of their paths, until they hold this many bytes.
    Drawn(u64),
}

#[derive(Args)]
struct Rows {
    /// The dataset, as `<owner>/<name>`
    repository: String,
    #[arg(long, default_value = "main")]
    revision: String,
    /// Globs of the paths to draw from; one after `!` leaves paths out
    #[arg(long, value_delimiter = ',', default_value = "*.parquet")]
    patterns: Vec<String>,
    /// Takes the row groups of all files in an order drawn by the hash of their places, until they
    /// hold this many rows
    #[arg(long)]
    rows: u64,
    #[arg(long, default_value = "text")]
    column: String,
    /// The folder of sources
    #[arg(long)]
    output: PathBuf,
}

#[derive(Args)]
struct Url {
    address: String,
    /// The folder the file lands in, beside a `.sha256` of it
    #[arg(long)]
    output: PathBuf,
    /// The size the source publishes
    #[arg(long)]
    size: Option<u64>,
    /// The SHA-256 the source publishes, as 64 hex digits
    #[arg(long, value_parser = parse_sha256)]
    sha256: Option<[u8; 32]>,
}

#[derive(Args)]
struct Sample {
    /// Glob of the shaped copy's Parquet files
    #[arg(long)]
    shaped: String,
    /// Glob of the source's Parquet files
    #[arg(long)]
    source: String,
    /// The column that names a row on both sides
    #[arg(long)]
    join: String,
    /// The text column compared
    #[arg(long)]
    compare: String,
    /// Rows drawn from the shaped copy
    #[arg(long, default_value_t = 2000)]
    rows: usize,
}

/// A file the source names: where it is, where it lands, and what it must be.
struct Wanted {
    address: String,
    path: PathBuf,
    size: u64,
    sha256: Option<[u8; 32]>,
    /// Names this version of the file, so that a part of another version is never resumed.
    version: String,
}

/// A file being fetched: the part its ranges are written into, and the journal of finished ones.
struct Part {
    wanted: usize,
    file: File,
    journal: File,
}

/// A range of a part that one task fetches.
struct Task {
    part: usize,
    start: u64,
    end: u64,
}

/// What one worker owns from task to task: its buffer, its pace, what it read and wrote, and the
/// files it failed on.
struct FetchWorker {
    buffer: Vec<u8>,
    pace: Pace,
    footprint: Footprint,
    failures: Vec<(usize, anyhow::Error)>,
}

/// Spaces what one worker receives, so that it stays under its share of the rate.
struct Pace {
    /// Bytes per second that this worker may receive, unlimited if none.
    share: Option<u64>,
    /// When the bytes received so far are due.
    due: Instant,
}

impl Pace {
    fn wait(&mut self, bytes: usize) {
        let Some(share) = self.share else { return };
        let now = Instant::now();
        // Time left idle is not saved up for a burst.
        self.due = self.due.max(now) + Duration::from_nanos(bytes as u64 * 1_000_000_000 / share);
        std::thread::sleep(self.due - now);
    }
}

/// The bytes of a file from `start` on, as one request took them, which the Parquet reader reads at
/// their places in the file.
struct Window {
    start: u64,
    bytes: Bytes,
    file_size: u64,
}

impl Window {
    fn held(&self, start: u64, end: u64) -> parquet::errors::Result<Bytes> {
        let held = self.start..=self.start + self.bytes.len() as u64;
        if start > end || !held.contains(&start) || !held.contains(&end) {
            return Err(ParquetError::General(format!("bytes {start}..{end} are outside {held:?}")));
        }
        Ok(self.bytes.slice((start - self.start) as usize..(end - self.start) as usize))
    }
}

impl Length for Window {
    fn len(&self) -> u64 {
        self.file_size
    }
}

impl ChunkReader for Window {
    type T = bytes::buf::Reader<Bytes>;

    fn get_read(&self, start: u64) -> parquet::errors::Result<Self::T> {
        Ok(self.held(start, self.start + self.bytes.len() as u64)?.reader())
    }

    fn get_bytes(&self, start: u64, length: usize) -> parquet::errors::Result<Bytes> {
        self.held(start, start + length as u64)
    }
}

/// What every fetch shares: the connections, and the rate that its workers split.
struct Fetcher {
    agent: ureq::Agent,
    /// Asks Wikimedia's host alone, with the contact that host asks for.
    wikimedia_agent: Option<ureq::Agent>,
    hub: String,
    /// The `Authorization` sent to the hub, from `HF_TOKEN`.
    token: Option<String>,
    rate: Option<u64>,
    range: u64,
}

/// A file a hub listing names.
struct Listed {
    path: String,
    size: u64,
    sha256: Option<[u8; 32]>,
    version: String,
}

/// Globs that take paths, and globs after `!` that leave them out.
struct Patterns {
    taken: Vec<glob::Pattern>,
    left_out: Vec<glob::Pattern>,
}

impl Patterns {
    fn new(patterns: &[impl AsRef<str>]) -> Result<Self> {
        let (mut taken, mut left_out) = (Vec::new(), Vec::new());
        for pattern in patterns.iter().map(AsRef::as_ref) {
            match pattern.strip_prefix('!') {
                Some(left) => left_out.push(glob::Pattern::new(left)?),
                None => taken.push(glob::Pattern::new(pattern)?),
            }
        }
        Ok(Self { taken, left_out })
    }

    fn take(&self, path: &str) -> bool {
        self.taken.iter().any(|pattern| pattern.matches(path))
            && !self.left_out.iter().any(|pattern| pattern.matches(path))
    }
}

/// How `escape` writes a slash.
#[derive(Clone, Copy)]
enum Slashes {
    Kept,
    Escaped,
}

/// Writes text as a part of a URL path: unreserved bytes as they are, and others as `%XX`.
fn escape(text: &str, slashes: Slashes) -> String {
    let mut escaped = String::with_capacity(text.len());
    for byte in text.bytes() {
        match (byte, slashes) {
            (b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'_' | b'.' | b'~', _) | (b'/', Slashes::Kept) => {
                escaped.push(byte as char)
            }
            _ => _ = write!(escaped, "%{byte:02X}"),
        }
    }
    escaped
}

/// The path beside `path` that has `extension` after its own name.
fn sibling(path: &Path, extension: &str) -> PathBuf {
    let mut name = path.as_os_str().to_owned();
    name.push(".");
    name.push(extension);
    name.into()
}

/// Writes a digest as 64 lowercase hex digits.
struct Hex<'digest>(&'digest [u8; 32]);

impl fmt::Display for Hex<'_> {
    fn fmt(&self, formatter: &mut fmt::Formatter) -> fmt::Result {
        self.0.iter().try_for_each(|byte| write!(formatter, "{byte:02x}"))
    }
}

fn parse_sha256(text: &str) -> Result<[u8; 32]> {
    ensure!(text.len() == 64 && text.bytes().all(|byte| byte.is_ascii_hexdigit()), "{text:?} is no SHA-256");
    let mut digest = [0; 32];
    for (byte, pair) in digest.iter_mut().zip(text.as_bytes().chunks(2)) {
        *byte = u8::from_str_radix(std::str::from_utf8(pair)?, 16)?;
    }
    Ok(digest)
}

fn parse_rate(text: &str) -> Result<u64> {
    let (digits, scale) = match text.as_bytes().last() {
        Some(b'K') => (&text[..text.len() - 1], 1_000),
        Some(b'M') => (&text[..text.len() - 1], 1_000_000),
        Some(b'G') => (&text[..text.len() - 1], 1_000_000_000),
        _ => (text, 1),
    };
    let rate = digits.parse::<u64>()?.checked_mul(scale).with_context(|| format!("a rate of {text} is too high"))?;
    ensure!(rate > 0, "a rate of nothing");
    Ok(rate)
}

/// The first byte and the whole size that a reply's `Content-Range` names.
fn content_range(reply: &ureq::http::Response<ureq::Body>) -> Option<(u64, u64)> {
    let range = reply.headers().get("content-range")?.to_str().ok()?.strip_prefix("bytes ")?;
    let (span, size) = range.split_once('/')?;
    Some((span.split_once('-')?.0.parse().ok()?, size.parse().ok()?))
}

/// The address that a `Link` header names as the next page.
fn next_page(link: &str) -> Option<String> {
    let next = link.split(',').find(|part| part.contains("rel=\"next\""))?;
    Some(next[next.find('<')? + 1..next.find('>')?].to_string())
}

/// Whether the server refuses the request itself, so that asking again cannot help.
fn is_refusal(error: &anyhow::Error) -> bool {
    matches!(error.downcast_ref::<ureq::Error>(), Some(ureq::Error::StatusCode(status))
        if (400..500).contains(status) && *status != 408 && *status != 429)
}

/// Whether the server says it is busy, so that asking again later can help.
fn is_busy(error: &anyhow::Error) -> bool {
    matches!(error.downcast_ref::<ureq::Error>(), Some(ureq::Error::StatusCode(408 | 429 | 503)))
}

/// Reads until `buffer` is full or the reader ends, and answers what it read before any failure.
fn fill(reader: &mut impl Read, buffer: &mut [u8]) -> (usize, std::io::Result<()>) {
    let mut filled = 0;
    while filled < buffer.len() {
        match reader.read(&mut buffer[filled..]) {
            Ok(0) => break,
            Ok(read) => filled += read,
            Err(error) if error.kind() == ErrorKind::Interrupted => {}
            Err(error) => return (filled, Err(error)),
        }
    }
    (filled, Ok(()))
}

/// What the path of a wanted file already holds.
enum Found {
    /// The file, beside a record of a digest that the source does not refuse.
    Named,
    /// A file of its size with no record, which the digest that the source names can check.
    Unrecorded,
    /// Nothing that stands for the file.
    Missing,
}

fn found(wanted: &Wanted) -> Found {
    if fs::metadata(&wanted.path).map(|metadata| metadata.len()).ok() != Some(wanted.size) {
        return Found::Missing;
    }
    match fs::read_to_string(sibling(&wanted.path, "sha256")) {
        Ok(record) => match record.get(..64).and_then(|digest| parse_sha256(digest).ok()) {
            Some(recorded) if wanted.sha256.is_none_or(|named| named == recorded) => Found::Named,
            _ => Found::Missing,
        },
        Err(_) if wanted.sha256.is_some() => Found::Unrecorded,
        Err(_) => Found::Missing,
    }
}

/// Writes the record of a named file's digest beside it, as `sha256sum` reads it, and prints it.
fn record(wanted: &Wanted, digest: &[u8; 32]) -> Result<()> {
    let name = wanted.path.file_name().context("a file with no name")?.to_string_lossy();
    fs::write(sibling(&wanted.path, "sha256"), format!("{}  {name}\n", Hex(digest)))?;
    println!("{}  {}", Hex(digest), wanted.path.display());
    Ok(())
}

/// Marks the files that workers failed on, and prints the first failure of each.
fn mark_failures(workers: &mut [FetchWorker], wanted: &[Wanted], failed: &mut [bool]) {
    for (at, error) in workers.iter_mut().flat_map(|worker| worker.failures.drain(..)) {
        if !std::mem::replace(&mut failed[at], true) {
            eprintln!("{}: {error:#}", wanted[at].path.display());
        }
    }
}

/// Opens the part of a wanted file at its size, and its journal, which it empties when it names
/// another version; answers the part and the ranges the journal holds.
fn open_part(wanted: &Wanted, at: usize) -> Result<(Part, Vec<(u64, u64)>)> {
    fs::create_dir_all(wanted.path.parent().context("a file with no folder")?)?;
    let file =
        OpenOptions::new().read(true).write(true).create(true).truncate(false).open(sibling(&wanted.path, "part"))?;
    file.set_len(wanted.size)?;
    let journal_path = sibling(&wanted.path, "journal");
    let heading = format!("version {} {}\n", wanted.size, wanted.version);
    let journaled = fs::read_to_string(&journal_path).unwrap_or_default();
    let ranges = journaled.strip_prefix(heading.as_str());
    if ranges.is_none() {
        fs::write(&journal_path, &heading)?;
    }
    let mut journal = OpenOptions::new().append(true).open(&journal_path)?;
    let ranges = ranges.unwrap_or_default();
    // A line torn by a crash names at most the bytes written before it, and ends where it stopped.
    if !ranges.is_empty() && !ranges.ends_with('\n') {
        journal.write_all(b"\n")?;
    }
    let mut done = Vec::new();
    for line in ranges.lines() {
        let Some((start, end)) = line.split_once(' ') else { continue };
        let (Ok(start), Ok(end)) = (start.parse::<u64>(), end.parse::<u64>()) else { continue };
        if start < end && end <= wanted.size {
            done.push((start, end));
        }
    }
    Ok((Part { wanted: at, file, journal }, done))
}

/// Calls `missing` with every range of `0..size` that no finished range covers, each at most
/// `range` long.
fn missing_ranges(mut done: Vec<(u64, u64)>, size: u64, range: u64, mut missing: impl FnMut(u64, u64)) -> Result<()> {
    done.sort_unstable();
    let step = usize::try_from(range)?;
    let mut gap =
        |start: u64, end: u64| (start..end).step_by(step).for_each(|first| missing(first, (first + range).min(end)));
    let mut covered = 0;
    for (start, end) in done {
        if start > covered {
            gap(covered, start);
        }
        covered = covered.max(end);
    }
    gap(covered, size);
    Ok(())
}

impl FetchWorker {
    /// The SHA-256 of the first `size` bytes of a file, read in the worker's buffer.
    fn sha256_of(&mut self, file: &File, size: u64) -> Result<[u8; 32]> {
        let mut state = sz::SHA256::new();
        let mut at = 0;
        while at < size {
            let chunk = &mut self.buffer[..BUFFER.min(usize::try_from(size - at)?)];
            file.read_exact_at(chunk, at)?;
            state.update(chunk);
            at += chunk.len() as u64;
        }
        self.footprint.read += size;
        Ok(state.digest())
    }

    /// Hashes a file found at its path with no record, and records it only if its digest is the
    /// one the source names, leaving any other file as it is.
    fn check_unrecorded(&mut self, wanted: &Wanted) -> Result<()> {
        let digest = self.sha256_of(&File::open(&wanted.path)?, wanted.size)?;
        let named = wanted.sha256.context("no digest to check it by")?;
        ensure!(digest == named, "it is there with SHA-256 {} and its source names {}", Hex(&digest), Hex(&named));
        record(wanted, &digest)
    }

    /// Hashes a finished part, and names it only if its digest is the one the source names, beside
    /// a record of the digest.
    fn name_part(&mut self, wanted: &Wanted, part: &Part) -> Result<()> {
        let digest = self.sha256_of(&part.file, wanted.size)?;
        let journal = sibling(&wanted.path, "journal");
        if let Some(named) = wanted.sha256
            && named != digest
        {
            // So that a rerun fetches the whole file again.
            fs::remove_file(&journal)?;
            bail!("its SHA-256 is {} and its source names {}", Hex(&digest), Hex(&named));
        }
        record(wanted, &digest)?;
        fs::rename(sibling(&wanted.path, "part"), &wanted.path)?;
        Ok(fs::remove_file(&journal)?)
    }
}

impl Fetcher {
    fn new(hub: &str, rate: Option<u64>, workers: usize) -> Self {
        let configured = |name: &str, redirects: u32| {
            ureq::Agent::config_builder()
                .timeout_connect(Some(CONNECT_WAIT))
                .timeout_recv_response(Some(Duration::from_secs(60)))
                .timeout_recv_body(Some(Duration::from_secs(600)))
                .max_idle_connections(workers)
                .max_idle_connections_per_host(workers)
                .max_redirects(redirects)
                .user_agent(name)
                .build()
                .new_agent()
        };
        let agent = configured("corpus-tools-fetch", 10);
        // It follows no redirect, so the contact reaches no host but the one asked.
        let contact = std::env::var(WIKIMEDIA_CONTACT).ok();
        let wikimedia_agent = contact.map(|contact| configured(&format!("corpus-tools-fetch ({contact})"), 0));
        let token = std::env::var("HF_TOKEN").ok().map(|token| format!("Bearer {token}"));
        Self { agent, wikimedia_agent, hub: hub.to_string(), token, rate, range: RANGE }
    }

    /// The agent that asks a host: the one with the contact for Wikimedia's, and the plain one
    /// else.
    fn agent_of(&self, host: &str) -> &ureq::Agent {
        match &self.wikimedia_agent {
            Some(agent) if host.eq_ignore_ascii_case(WIKIMEDIA_HOST) => agent,
            _ => &self.agent,
        }
    }

    fn get(&self, address: &str) -> ureq::RequestBuilder<ureq::typestate::WithoutBody> {
        // Ranges count bytes as stored, so nothing may be compressed on the way.
        let request = self.agent.get(address).header("Accept-Encoding", "identity");
        match &self.token {
            Some(token) if address.strip_prefix(&self.hub).is_some_and(|path| path.starts_with('/')) => {
                request.header("Authorization", token)
            }
            _ => request,
        }
    }

    /// The JSON reply at an address, and the next page that its `Link` names.
    fn json(&self, address: &str, footprint: &mut Footprint) -> Result<(serde_json::Value, Option<String>)> {
        let mut reply = self.get(address).call().with_context(|| address.to_string())?;
        let next = reply.headers().get("link").and_then(|link| link.to_str().ok()).and_then(next_page);
        let body = reply.body_mut().read_to_vec()?;
        footprint.read += body.len() as u64;
        Ok((serde_json::from_slice(&body)?, next))
    }

    /// The commit a revision of a hub dataset is at, and the files there whose paths the patterns
    /// take, in the order of their paths.
    fn list_hub(
        &self,
        repository: &str,
        revision: &str,
        patterns: &Patterns,
        footprint: &mut Footprint,
    ) -> Result<(String, Vec<Listed>)> {
        let revision = escape(revision, Slashes::Escaped);
        let (dataset, _) =
            self.json(&format!("{}/api/datasets/{repository}/revision/{revision}", self.hub), footprint)?;
        let commit = dataset["sha"].as_str().context("the hub names no commit")?.to_string();
        let mut address = format!("{}/api/datasets/{repository}/tree/{commit}?recursive=true", self.hub);
        let mut listed = Vec::new();
        loop {
            let (page, next) = self.json(&address, footprint)?;
            for entry in page.as_array().context("a listing that is no list")? {
                let path = entry["path"].as_str().context("a listed file with no path")?;
                if entry["type"] != "file" || !patterns.take(path) {
                    continue;
                }
                let is_inside = Path::new(path).components().all(|part| matches!(part, Component::Normal(_)));
                ensure!(is_inside, "the hub lists {path:?}, which is not inside the dataset");
                let size = entry["size"].as_u64().context("a listed file with no size")?;
                let lfs = entry["lfs"]["oid"].as_str();
                let version = lfs.or(entry["oid"].as_str()).context("a listed file with no oid")?.to_string();
                let sha256 = lfs.map(parse_sha256).transpose()?;
                listed.push(Listed { path: path.to_string(), size, sha256, version });
            }
            match next {
                Some(next) => address = next,
                None => break,
            }
        }
        listed.sort_unstable_by(|left, right| left.path.cmp(&right.path));
        Ok((commit, listed))
    }

    /// The files of a hub dataset to fetch into `<output>/<owner>--<name>`.
    fn hub_files(
        &self,
        repository: &str,
        revision: &str,
        patterns: &[impl AsRef<str>],
        taken: Taken,
        output: &Path,
        footprint: &mut Footprint,
    ) -> Result<Vec<Wanted>> {
        let (commit, mut listed) = self.list_hub(repository, revision, &Patterns::new(patterns)?, footprint)?;
        ensure!(!listed.is_empty(), "no file of {repository} at {revision} matches");
        match taken {
            Taken::All => {}
            Taken::First(files) => listed.truncate(files),
            Taken::Drawn(bytes) => {
                listed.sort_by_cached_key(|file| rank(&[&file.path]));
                let mut held = 0;
                listed.retain(|file| {
                    let is_taken = held < bytes;
                    held += file.size;
                    is_taken
                });
            }
        }
        let bytes: u64 = listed.iter().map(|file| file.size).sum();
        let digested = listed.iter().filter(|file| file.sha256.is_some()).count();
        let count = listed.len();
        println!(
            "{repository} at {revision} is commit {commit}: {count} files of {bytes} bytes, {digested} with a SHA-256"
        );
        let folder = output.join(repository_folder(repository));
        let wanted = listed.into_iter().map(|file| Wanted {
            address: format!(
                "{}/datasets/{repository}/resolve/{commit}/{}",
                self.hub,
                escape(&file.path, Slashes::Kept)
            ),
            path: folder.join(&file.path),
            size: file.size,
            sha256: file.sha256,
            version: file.version,
        });
        Ok(wanted.collect())
    }

    /// Where the hub redirects a file's address, whose ranges then count against no limit of the
    /// hub's for as long as the address is good, which is about an hour.
    fn destination(&self, address: &str) -> Result<String> {
        parquet_and_tar_shards::retry(Path::new(address), || {
            let request = self.get(address).config().max_redirects(0).max_redirects_will_error(false).build();
            let reply = request.header("Range", "bytes=0-0").call()?;
            let moved = reply.headers().get("location").and_then(|location| location.to_str().ok());
            Ok(moved.filter(|_| reply.status().is_redirection()).unwrap_or(address).to_string())
        })
    }

    /// The bytes `start..end` of a file, asked again after a wait while a reply fails.
    fn range(&self, address: &str, start: u64, end: u64, worker: &mut FetchWorker) -> Result<Bytes> {
        let bytes = parquet_and_tar_shards::retry(Path::new(address), || {
            // The hub's token goes to the hub alone.
            let request = match address.starts_with(&self.hub) {
                true => self.get(address),
                false => self.agent.get(address).header("Accept-Encoding", "identity"),
            };
            let mut reply = request.header("Range", format!("bytes={start}-{}", end - 1)).call()?;
            ensure!(reply.status() == 206, "a reply of status {}", reply.status());
            let bytes = reply.body_mut().with_config().limit(end - start + 1).read_to_vec()?;
            ensure!(bytes.len() as u64 == end - start, "a reply of {} bytes for {}", bytes.len(), end - start);
            Ok(bytes)
        })?;
        worker.footprint.read += bytes.len() as u64;
        worker.pace.wait(bytes.len());
        Ok(bytes.into())
    }

    /// The file at a plain address to fetch into `folder`, of the size and version served.
    fn url_file(&self, address: &str, folder: &Path, size: Option<u64>, sha256: Option<[u8; 32]>) -> Result<Wanted> {
        let mut reply = self.get(address).header("Range", "bytes=0-0").call().with_context(|| address.to_string())?;
        ensure!(reply.status() == 206, "{address} serves no ranges");
        let (_, served) = content_range(&reply).with_context(|| format!("{address} names no size"))?;
        let headers = reply.headers();
        let tag = headers.get("etag").or(headers.get("last-modified")).and_then(|tag| tag.to_str().ok());
        let version = tag.unwrap_or_default().to_string();
        reply.body_mut().read_to_vec()?;
        if let Some(size) = size {
            ensure!(served == size, "{address} holds {served} bytes, and its source publishes {size}");
        }
        let name = address.split(['?', '#']).next().and_then(|address| address.rsplit('/').next());
        let name = name.filter(|name| !name.is_empty() && *name != "." && *name != "..");
        let name = name.with_context(|| format!("{address} names no file"))?;
        Ok(Wanted { address: address.to_string(), path: folder.join(name), size: served, sha256, version })
    }

    /// Receives what a reply holds of `at..end` into the part, moving `at` past every byte written.
    fn receive(&self, address: &str, file: &File, at: &mut u64, end: u64, worker: &mut FetchWorker) -> Result<()> {
        let mut reply = self.get(address).header("Range", format!("bytes={at}-{}", end - 1)).call()?;
        let first = match reply.status().as_u16() {
            206 => content_range(&reply).context("a partial reply that names no range")?.0,
            200 => 0,
            status => bail!("a reply of status {status}"),
        };
        ensure!(first == *at, "a reply from byte {first} to a request from byte {at}");
        let mut body = reply.body_mut().as_reader();
        while *at < end {
            let wanted = worker.buffer.len().min(usize::try_from(end - *at)?);
            let (filled, outcome) = fill(&mut body, &mut worker.buffer[..wanted]);
            file.write_all_at(&worker.buffer[..filled], *at)?;
            *at += filled as u64;
            worker.footprint.read += filled as u64;
            worker.footprint.written += filled as u64;
            outcome?;
            ensure!(filled == wanted, "the reply ended at byte {at}");
            worker.pace.wait(filled);
        }
        Ok(())
    }

    /// Fetches `start..end` of a file into its part, asking again from where a reply stopped, and
    /// waiting longer after each attempt that brought nothing.
    fn fetch_range(&self, address: &str, file: &File, start: u64, end: u64, worker: &mut FetchWorker) -> Result<()> {
        let (mut at, mut attempts, mut wait) = (start, 0, FIRST_WAIT);
        loop {
            let before = at;
            let Err(error) = self.receive(address, file, &mut at, end, worker) else { return Ok(()) };
            if at > before {
                (attempts, wait) = (0, FIRST_WAIT);
            }
            attempts += 1;
            if attempts == ATTEMPTS || is_refusal(&error) {
                return Err(error.context(format!("bytes {at} to {end} of {address}")));
            }
            std::thread::sleep(wait);
            wait = (wait * 2).min(LAST_WAIT);
        }
    }

    /// Fetches the wanted files that are not yet named, and fails unless every one is named in the
    /// end.
    fn fetch_all(&self, wanted: &[Wanted], pool: &mut fu::ThreadPool, footprint: &mut Footprint) -> Result<()> {
        let (mut unrecorded, mut parts, mut tasks, mut present) = (Vec::new(), Vec::new(), Vec::new(), 0);
        for (at, file) in wanted.iter().enumerate() {
            match found(file) {
                Found::Named => present += 1,
                Found::Unrecorded => unrecorded.push(at),
                Found::Missing => {
                    let (part, done) = open_part(file, at).with_context(|| file.path.display().to_string())?;
                    missing_ranges(done, file.size, self.range, |start, end| {
                        tasks.push(Task { part: parts.len(), start, end })
                    })?;
                    parts.push(part);
                }
            }
        }
        // The rate is split among the workers that have a range to fetch.
        let fetching = tasks.len().clamp(1, pool.threads_count()) as u64;
        let share = self.rate.map(|rate| (rate / fetching).max(1));
        let mut workers: Vec<_> = (0..pool.threads_count())
            .map(|_| FetchWorker {
                buffer: vec![0; BUFFER],
                pace: Pace { share, due: Instant::now() },
                footprint: Footprint::start(),
                failures: Vec::new(),
            })
            .collect();
        let mut failed = vec![false; wanted.len()];
        fu::fold_with_scratch(
            pool,
            fu::ParallelRange::new(0..unrecorded.len()),
            fu::DynamicScheduler,
            &mut workers,
            |worker, at, _, _| {
                let checked = worker.check_unrecorded(&wanted[unrecorded[at]]);
                worker.failures.extend(checked.err().map(|error| (unrecorded[at], error)));
            },
        )?;
        fu::fold_with_scratch(
            pool,
            fu::ParallelRange::new(0..tasks.len()),
            fu::DynamicScheduler,
            &mut workers,
            |worker, at, _, _| {
                let Task { part, start, end } = tasks[at];
                let Part { wanted: file, file: part_file, journal } = &parts[part];
                let fetched = self.fetch_range(&wanted[*file].address, part_file, start, end, worker);
                // No sync: the digest refuses a part whose journal ran ahead of its bytes.
                let journaled =
                    fetched.and_then(|()| Ok((&*journal).write_all(format!("{start} {end}\n").as_bytes())?));
                worker.failures.extend(journaled.err().map(|error| (*file, error)));
            },
        )?;
        mark_failures(&mut workers, wanted, &mut failed);
        let finished: Vec<&Part> = parts.iter().filter(|part| !failed[part.wanted]).collect();
        fu::fold_with_scratch(
            pool,
            fu::ParallelRange::new(0..finished.len()),
            fu::DynamicScheduler,
            &mut workers,
            |worker, at, _, _| {
                let named = worker.name_part(&wanted[finished[at].wanted], finished[at]);
                worker.failures.extend(named.err().map(|error| (finished[at].wanted, error)));
            },
        )?;
        mark_failures(&mut workers, wanted, &mut failed);
        for worker in &workers {
            footprint.add(&worker.footprint);
        }
        let failures = failed.iter().filter(|&&failed| failed).count();
        let checked = unrecorded.iter().filter(|&&at| !failed[at]).count();
        let fetched = parts.iter().filter(|part| !failed[part.wanted]).count();
        let count = wanted.len();
        println!(
            "{count} files: {present} were there, {checked} checked where they were, {fetched} fetched, {failures} failed"
        );
        ensure!(failures == 0, "{failures} of {count} files failed");
        Ok(())
    }
}

/// The variable that holds the contact Wikimedia asks of those who fetch from it.
const WIKIMEDIA_CONTACT: &str = "WIKIMEDIA_CONTACT";
/// The one host that the contact is sent to, and that renders.
const WIKIMEDIA_HOST: &str = "upload.wikimedia.org";
/// What is read first of every file: enough for the header of nearly any picture.
const FIRST_READ_BYTES: usize = 64 << 10;
/// The bytes after which a worker finishes its archive and opens the next.
const ARCHIVE_BYTES: usize = 64 << 20;
/// Failures one after another after which a lane leaves its host for a rerun.
const FAILURES_THAT_END_A_LANE: usize = 3;
/// The rows of a table of fetched files in one group.
const FETCHED_IN_GROUP: usize = 8192;

/// Why a file is left out for good, which asking again would not change.
#[derive(Debug)]
struct Refusal(String);

impl fmt::Display for Refusal {
    fn fmt(&self, out: &mut fmt::Formatter) -> fmt::Result {
        out.write_str(&self.0)
    }
}

impl std::error::Error for Refusal {}

/// How far into a file its wanted detail reaches, as far as the bytes read so far tell.
enum DetailReach {
    /// The first bytes up to here hold all that is wanted.
    Enough(usize),
    /// The reach is known only once the file is read up to here.
    Until(usize),
    /// No part of the file decodes by itself.
    Whole,
}

/// What a file holds, and whether its end came or it was left at its reach.
struct Fetched {
    kind: MediaKind,
    is_whole: bool,
}

/// A host that renders a file at the size its address asks for.
struct HostRenderer {
    host: &'static str,
    /// Writes the address of a rendering into `rendered`, and answers whether it wrote one: the
    /// largest under the wanted detail at step 0, and the next smaller at each step after.
    render: fn(address: &str, detail: &WantedDetail, step: usize, rendered: &mut String) -> bool,
}

const HOST_RENDERERS: &[HostRenderer] = &[HostRenderer { host: WIKIMEDIA_HOST, render: render_wikimedia }];

/// The widths Wikimedia renders a picture at, and the lines it renders a film at, largest first.
const WIKIMEDIA_WIDTHS: [usize; 5] = [1920, 1280, 960, 500, 330];
const WIKIMEDIA_LINES: [usize; 5] = [1080, 720, 480, 360, 240];
const PICTURE_ENDINGS: [&str; 2] = [".jpg", ".jpeg"];
const FILM_ENDINGS: [&str; 4] = [".webm", ".ogv", ".mp4", ".mov"];

/// The address of Wikimedia's rendering of a file under the wanted pixels: of a picture at one of
/// its widths, taken as four to three, and of a film at one of its heights, taken as sixteen to
/// nine.
fn render_wikimedia(address: &str, detail: &WantedDetail, step: usize, rendered: &mut String) -> bool {
    let Some((folders, name)) = address.rsplit_once('/') else { return false };
    let Some((root, hashed)) = folders.split_once("/commons/") else { return false };
    if hashed.starts_with("thumb/") || hashed.starts_with("transcoded/") {
        return false;
    }
    let ends_with = |ending: &&str| {
        name.len() > ending.len()
            && name.as_bytes()[name.len() - ending.len()..].eq_ignore_ascii_case(ending.as_bytes())
    };
    if PICTURE_ENDINGS.iter().any(ends_with) {
        let fits = |width: &usize| width * width * 3 / 4 <= detail.pixels;
        let Some(width) = WIKIMEDIA_WIDTHS.into_iter().filter(fits).nth(step) else { return false };
        write!(rendered, "{root}/commons/thumb/{hashed}/{name}/{width}px-{name}").is_ok()
    } else if FILM_ENDINGS.iter().any(ends_with) {
        let fits = |lines: &usize| lines * lines * 16 / 9 <= detail.pixels;
        let Some(lines) = WIKIMEDIA_LINES.into_iter().filter(fits).nth(step) else { return false };
        write!(rendered, "{root}/commons/transcoded/{hashed}/{name}/{name}.{lines}p.vp9.webm").is_ok()
    } else {
        false
    }
}

/// The host an address names, as a slice of the address, or nothing where it names none: what
/// stands after the scheme and any user, before a port, a path, a query or a fragment.
fn host_name(address: &str) -> &str {
    let Some((_, rest)) = address.split_once("://") else { return "" };
    let authority = rest.split(['/', '?', '#']).next().unwrap_or_default();
    let host = authority.rsplit_once('@').map_or(authority, |(_, host)| host);
    host.split_once(':').map_or(host, |(host, _)| host)
}

/// Orders hosts without regard to the case of their letters, which a name does not tell apart.
fn compare_hosts(left: &str, right: &str) -> Ordering {
    let folded = |byte: u8| byte.to_ascii_lowercase();
    left.bytes().map(folded).cmp(right.bytes().map(folded))
}

/// Places of the list sorted by host that hold addresses of one host, read in turn by one worker.
struct HostLane {
    places: Range<usize>,
}

/// Cuts a list sorted by host into at most `connections` lanes for each host.
fn lanes_by_host(sorted: &[(&str, &AddressedFile)], connections: NonZeroUsize) -> Vec<HostLane> {
    let mut lanes = Vec::new();
    let mut start = 0;
    for run in sorted.chunk_by(|left, right| left.0.eq_ignore_ascii_case(right.0)) {
        let (end, length) = (start + run.len(), run.len().div_ceil(connections.get()));
        lanes.extend((start..end).step_by(length).map(|first| HostLane { places: first..(first + length).min(end) }));
        start = end;
    }
    lanes
}

fn detail_reach(
    kind: MediaKind,
    head: &[u8],
    size: Option<u64>,
    detail: &WantedDetail,
    probed: &Path,
) -> Result<DetailReach> {
    match kind {
        MediaKind::Picture => Ok(picture_reach(head)),
        MediaKind::Film | MediaKind::Recording => seconds_reach(head, size, detail.seconds, probed),
    }
}

/// How far a picture is wanted: whole. The first scans of a progressive JPEG decode by themselves,
/// but shrunk to the pixels wanted they fall under 40 dB of the whole file for seven in ten.
fn picture_reach(head: &[u8]) -> DetailReach {
    match JpegFrame::read(head) {
        JpegHeader::Unfinished => DetailReach::Until(2 * head.len()),
        JpegHeader::Frame(_) | JpegHeader::NoJpeg => DetailReach::Whole,
    }
}

/// What the first bytes of a film or a recording say of its length: its seconds where its
/// container states them, and else the bits a second that its streams state.
enum StatedLength {
    Seconds(f64),
    BitsPerSecond(f64),
    Unknown,
}

/// Reads the stated length with ffprobe, from `probed`, a file of the worker's own.
fn probe_length(head: &[u8], probed: &Path) -> Result<StatedLength> {
    fs::write(probed, head)?;
    let mut command = Command::new("ffprobe");
    command.args([
        "-v",
        "error",
        "-show_entries",
        "format=duration:stream=bit_rate",
        "-of",
        "default=noprint_wrappers=1",
    ]);
    let report = command.arg(probed).output().context("ffprobe did not start")?;
    let (mut seconds, mut bits) = (None, 0.0);
    let stated = |value: &str| value.trim().parse::<f64>().ok().filter(|value| value.is_finite() && *value > 0.0);
    for line in str::from_utf8(&report.stdout).unwrap_or_default().lines() {
        match line.split_once('=') {
            Some(("duration", value)) => seconds = stated(value),
            Some(("bit_rate", value)) => bits += stated(value).unwrap_or(0.0),
            _ => {}
        }
    }
    Ok(match (seconds, bits > 0.0) {
        (Some(seconds), _) => StatedLength::Seconds(seconds),
        (None, true) => StatedLength::BitsPerSecond(bits),
        (None, false) => StatedLength::Unknown,
    })
}

/// How far a film or a recording is wanted: the share of its bytes that the wanted seconds are of
/// its length, or the bytes of those seconds at its stated rate, and a quarter more either way,
/// since the rate of a file varies.
fn seconds_reach(head: &[u8], size: Option<u64>, seconds: f64, probed: &Path) -> Result<DetailReach> {
    if seconds.is_infinite() {
        return Ok(DetailReach::Whole);
    }
    let reach = match (probe_length(head, probed)?, size) {
        (StatedLength::Seconds(length), _) if length <= seconds => return Ok(DetailReach::Whole),
        (StatedLength::Seconds(length), Some(size)) => size as f64 * seconds / length,
        (StatedLength::Seconds(_), None) => return Ok(DetailReach::Whole),
        (StatedLength::BitsPerSecond(bits), _) => bits / 8.0 * seconds,
        // A header that is not whole yet is read further, and one that is says nothing.
        (StatedLength::Unknown, _) if head.len() < 16 * FIRST_READ_BYTES => {
            return Ok(DetailReach::Until(4 * head.len()));
        }
        (StatedLength::Unknown, _) => return Ok(DetailReach::Whole),
    };
    let reach = (reach * 1.25) as usize;
    Ok(if head.len() >= reach { DetailReach::Enough(head.len()) } else { DetailReach::Until(reach) })
}

/// The names that the tables of a folder settle, which a rerun does not ask for again, and the
/// number its first new archive takes, past every archive and table there.
struct SettledNames {
    names: HashSet<String>,
    next_archive: usize,
}

impl SettledNames {
    fn read(folder: &Path, failed_again: bool) -> Result<Self> {
        fs::create_dir_all(folder)?;
        let mut settled = Self { names: HashSet::new(), next_archive: 0 };
        let pattern = folder.join("fetched-*.*");
        for path in glob::glob(pattern.to_str().context("the glob is not UTF-8")?)? {
            let path = path?;
            let number = path.file_stem().and_then(|stem| stem.to_str()).and_then(|stem| stem.strip_prefix("fetched-"));
            let number: usize = number.and_then(|number| number.parse().ok()).context("an archive with no number")?;
            settled.next_archive = settled.next_archive.max(number + 1);
            // A killed run leaves an archive without its table, whose number is taken all the same.
            if path.extension().is_none_or(|extension| extension != "parquet") {
                continue;
            }
            let mut read = 0;
            read_columns(&path, &["name", "outcome", "tar_byte_offset"], &mut read, |batch| {
                let (names, outcomes) = (text_values(batch, "name")?, text_values(batch, "outcome")?);
                let offsets = batch.column_by_name("tar_byte_offset").context("a table with no offsets")?;
                for row in 0..batch.num_rows() {
                    // A table rebuilt from its archive has the bytes of a file and no outcome.
                    let is_settled = match text_at(&outcomes, row) {
                        Some(outcome) => outcome != "failed" || !failed_again,
                        None => offsets.is_valid(row),
                    };
                    if let (Some(name), true) = (text_at(&names, row), is_settled) {
                        settled.names.insert(name.to_string());
                    }
                }
                Ok(())
            })?;
        }
        Ok(settled)
    }
}

/// What one worker owns while it reads addressed files: its buffers, its archive, the rows of
/// its table, its pace and its counts.
struct AddressWorker {
    /// The file being read.
    head: Vec<u8>,
    /// The address of a rendering, written by a renderer.
    rendered: String,
    /// The size the host named of the file being read.
    whole_bytes: Option<u64>,
    /// Shrinks a picture that holds more pixels than are wanted, before it is kept.
    shrinker: PictureShrinker,
    /// A file ffprobe reads a head from.
    probed: PathBuf,
    folder: PathBuf,
    /// The number of the open archive, and how far apart this worker's numbers lie.
    number: usize,
    step: usize,
    table: PathBuf,
    archive: tar::Builder<BufWriter<File>>,
    archive_end: usize,
    names: StringBuilder,
    addresses: StringBuilder,
    asked: StringBuilder,
    media: StringBuilder,
    outcomes: StringBuilder,
    whole: Int64Builder,
    offsets: Int64Builder,
    lengths: Int64Builder,
    /// The bytes this worker may fetch before it stops.
    share: Option<u64>,
    written: u64,
    pace: Pace,
    /// How long it waits before it asks a busy host again, doubling while the host stays busy.
    wait: Duration,
    /// Files of the current lane that failed one after another.
    failed_in_a_row: usize,
    read: u64,
    outcome_counts: [usize; 6],
    failure: Option<anyhow::Error>,
}

const OUTCOMES: [&str; 6] = ["whole", "head", "gone", "refused", "failed", "shrunk"];

impl AddressWorker {
    /// The worker whose archives take `number` and every `step`-th number after it.
    fn new(folder: &Path, number: usize, step: usize, share: Option<u64>, rate: Option<u64>) -> Result<Self> {
        let table = folder.join(format!("fetched-{number:06}.parquet"));
        let archive = tar::Builder::new(BufWriter::new(File::create_new(table.with_extension("tar"))?));
        Ok(Self {
            folder: folder.to_path_buf(),
            number,
            step,
            head: Vec::new(),
            rendered: String::new(),
            whole_bytes: None,
            shrinker: PictureShrinker::new()?,
            probed: folder.join(format!("probed-{number:06}")),
            table,
            archive,
            archive_end: 0,
            names: StringBuilder::new(),
            addresses: StringBuilder::new(),
            asked: StringBuilder::new(),
            media: StringBuilder::new(),
            outcomes: StringBuilder::new(),
            whole: Int64Builder::new(),
            offsets: Int64Builder::new(),
            lengths: Int64Builder::new(),
            share,
            written: 0,
            pace: Pace { share: rate, due: Instant::now() },
            wait: FIRST_WAIT,
            failed_in_a_row: 0,
            read: 0,
            outcome_counts: [0; 6],
            failure: None,
        })
    }

    fn has_its_share(&self) -> bool {
        self.share.is_some_and(|share| self.read >= share) || self.failure.is_some()
    }

    /// Appends the file just read to the archive and its row to the table, or the row alone of a
    /// file that did not come; after a busy host it waits before the lane goes on.
    fn record(&mut self, name: &str, address: &str, pixels: usize, fetched: Result<Fetched>) {
        // A whole picture above the pixels wanted is shrunk to them, and only that is kept.
        let shrunk = match &fetched {
            Ok(Fetched { kind: MediaKind::Picture, is_whole: true }) => self.shrinker.shrink(&self.head, pixels),
            _ => None,
        };
        let is_shrunk = shrunk.is_some();
        if let Some(shrunk) = shrunk {
            self.head = shrunk;
        }
        let outcome = match &fetched {
            Ok(Fetched { is_whole: true, .. }) if is_shrunk => 5,
            Ok(Fetched { is_whole: true, .. }) => 0,
            Ok(Fetched { is_whole: false, .. }) => 1,
            Err(error) => match error.downcast_ref::<ureq::Error>() {
                Some(ureq::Error::StatusCode(404 | 410)) => 2,
                Some(ureq::Error::StatusCode(status))
                    if (400..500).contains(status) && ![408, 429].contains(status) =>
                {
                    3
                }
                Some(_) => 4,
                None if error.downcast_ref::<std::io::Error>().is_some() => 4,
                None => 3,
            },
        };
        self.outcome_counts[outcome] += 1;
        self.names.append_value(name);
        self.addresses.append_value(address);
        self.asked.append_value(if self.rendered.is_empty() { address } else { &self.rendered });
        self.outcomes.append_value(OUTCOMES[outcome]);
        self.whole.append_option(self.whole_bytes.and_then(|size| i64::try_from(size).ok()));
        self.whole_bytes = None;
        match fetched {
            Ok(fetched) => {
                self.media.append_value(fetched.kind.name());
                if let Err(error) = self.append_member(name) {
                    self.failure = Some(error);
                }
                (self.wait, self.failed_in_a_row) = (FIRST_WAIT, 0);
            }
            Err(error) => {
                self.media.append_null();
                self.offsets.append_null();
                self.lengths.append_null();
                self.failed_in_a_row = if outcome == 4 { self.failed_in_a_row + 1 } else { 0 };
                if self.failed_in_a_row == FAILURES_THAT_END_A_LANE {
                    eprintln!("{} is left for a rerun after {address}: {error:#}", host_name(address));
                }
            }
        }
    }

    fn append_member(&mut self, name: &str) -> Result<()> {
        // A longer name takes a block of its own before the member's header, which would move it.
        ensure!(name.len() < 100, "{name:?} is too long a name for a member");
        let mut header = tar::Header::new_gnu();
        header.set_size(self.head.len() as u64);
        header.set_mode(0o644);
        self.archive.append_data(&mut header, name, self.head.as_slice())?;
        self.offsets.append_value(i64::try_from(self.archive_end + TAR_BLOCK)?);
        self.lengths.append_value(i64::try_from(self.head.len())?);
        self.archive_end += TAR_BLOCK + self.head.len().next_multiple_of(TAR_BLOCK);
        self.written += self.head.len() as u64;
        // A full archive is finished with its table and the next one opened, so that finished
        // parts appear while the run goes on.
        if self.archive_end >= ARCHIVE_BYTES {
            self.finish_part()?;
            self.number += self.step;
            self.table = self.folder.join(format!("fetched-{:06}.parquet", self.number));
            let archive = File::create_new(self.table.with_extension("tar"))?;
            (self.archive, self.archive_end) = (tar::Builder::new(BufWriter::new(archive)), 0);
        }
        Ok(())
    }

    /// Ends the last archive with its table, and adds what the worker read and wrote.
    fn close(&mut self, footprint: &mut Footprint) -> Result<()> {
        if let Some(error) = self.failure.take() {
            return Err(error);
        }
        self.finish_part()?;
        _ = fs::remove_file(&self.probed);
        footprint.read += self.read;
        footprint.written += self.written;
        Ok(())
    }

    /// Ends the open archive and writes the table beside it, which marks the pair as finished.
    fn finish_part(&mut self) -> Result<()> {
        self.archive.get_mut().flush()?;
        self.archive.finish()?;
        let text = |name: &str| Field::new(name, DataType::Utf8, true);
        let number = |name: &str| Field::new(name, DataType::Int64, true);
        let schema = Arc::new(Schema::new(vec![
            text("name"),
            text("address"),
            text("asked"),
            text("media"),
            text("outcome"),
            number("whole_bytes"),
            number("tar_byte_offset"),
            number("tar_byte_length"),
        ]));
        let columns: Vec<ArrayRef> = vec![
            Arc::new(self.names.finish()),
            Arc::new(self.addresses.finish()),
            Arc::new(self.asked.finish()),
            Arc::new(self.media.finish()),
            Arc::new(self.outcomes.finish()),
            Arc::new(self.whole.finish()),
            Arc::new(self.offsets.finish()),
            Arc::new(self.lengths.finish()),
        ];
        let batch = RecordBatch::try_new(schema.clone(), columns)?;
        let mut writer = parquet_and_tar_shards::writer(File::create_new(&self.table)?, schema, FETCHED_IN_GROUP)?;
        writer.write(&batch)?;
        writer.close()?;
        Ok(())
    }
}

impl Fetcher {
    /// Reads every listed file that the tables of `folder` have not settled, lane by lane, into an
    /// archive and a table of each worker's own.
    #[allow(clippy::too_many_arguments)]
    fn fetch_addressed(
        &self,
        files: &AddressedFiles,
        detail: &WantedDetail,
        connections_per_host: NonZeroUsize,
        folder: &Path,
        bytes: Option<u64>,
        threads: usize,
        failed_again: bool,
        footprint: &mut Footprint,
    ) -> Result<()> {
        let settled = SettledNames::read(folder, failed_again)?;
        let mut taken = HashSet::new();
        // Of a name listed twice, the first address alone is fetched.
        let is_open = |file: &&AddressedFile| {
            let name = files.text(&file.name);
            !settled.names.contains(name) && taken.insert(name)
        };
        // Each host is a slice of its address in the arena, so the list holds no text of its own.
        let mut open: Vec<(&str, &AddressedFile)> =
            files.listed.iter().filter(is_open).map(|file| (host_name(files.text(&file.address)), file)).collect();
        open.sort_by(|left, right| compare_hosts(left.0, right.0));
        let needs_contact = open.iter().any(|(host, _)| host.eq_ignore_ascii_case(WIKIMEDIA_HOST));
        ensure!(
            self.wikimedia_agent.is_some() || !needs_contact,
            "set {WIKIMEDIA_CONTACT} to fetch from {WIKIMEDIA_HOST}"
        );
        let mut lanes = lanes_by_host(&open, connections_per_host);
        // Longest first, so that dealing them out in turn gives every worker about as much.
        lanes.sort_by_key(|lane| std::cmp::Reverse(lane.places.len()));
        let active = lanes.len().clamp(1, threads);
        let share = bytes.map(|bytes| bytes / active as u64);
        let rate = self.rate.map(|rate| (rate / active as u64).max(1));
        let mut workers = (0..active)
            .map(|worker| AddressWorker::new(folder, settled.next_archive + worker, active, share, rate))
            .collect::<Result<Vec<_>>>()?;
        // A worker waits on a socket nearly all its time, so each is a plain thread that sleeps
        // there and ends with its last lane; a pool whose idle workers spin would burn every core.
        std::thread::scope(|scope| {
            for (place, worker) in workers.iter_mut().enumerate() {
                let (lanes, open) = (&lanes, &open);
                scope.spawn(move || {
                    for lane in lanes.iter().skip(place).step_by(active) {
                        // A lane is of one host, so its agent and its renderer are found once.
                        let host = open[lane.places.start].0;
                        let agent = self.agent_of(host);
                        let renderer = HOST_RENDERERS.iter().find(|renderer| renderer.host.eq_ignore_ascii_case(host));
                        let needs_https = host.eq_ignore_ascii_case(WIKIMEDIA_HOST);
                        (worker.failed_in_a_row, worker.wait) = (0, FIRST_WAIT);
                        for (_, file) in &open[lane.places.clone()] {
                            if worker.has_its_share() {
                                return;
                            }
                            // A host that stopped answering is left; a rerun asks for the rest.
                            if worker.failed_in_a_row == FAILURES_THAT_END_A_LANE {
                                break;
                            }
                            let address = files.text(&file.address);
                            let mut attempts = 0;
                            let fetched = loop {
                                worker.rendered.clear();
                                let fetched = match !needs_https || address.starts_with("https://") {
                                    true => self.fetch_rendered(agent, renderer, address, detail, worker),
                                    false => Err(Refusal("the contact goes over HTTPS alone".into()).into()),
                                };
                                attempts += 1;
                                // A host that says it is busy is asked again for the same file,
                                // later.
                                if !fetched.as_ref().is_err_and(is_busy) || attempts == ATTEMPTS {
                                    break fetched;
                                }
                                std::thread::sleep(worker.wait);
                                worker.wait = (worker.wait * 2).min(LAST_WAIT);
                            };
                            worker.record(files.text(&file.name), address, detail.pixels, fetched);
                        }
                    }
                });
            }
        });
        // Every worker writes its last table, whichever of them failed.
        workers.iter_mut().map(|worker| worker.close(footprint)).fold(Ok(()), Result::and)?;
        let mut counts = [0; 6];
        for worker in &workers {
            counts.iter_mut().zip(worker.outcome_counts).for_each(|(count, of_worker)| *count += of_worker);
        }
        let left = open.len() - counts.iter().sum::<usize>();
        println!(
            "{} addresses open: {} whole, {} shrunk, {} heads, {} gone, {} refused, {} failed, {left} left for a rerun",
            open.len(),
            counts[0],
            counts[5],
            counts[1],
            counts[2],
            counts[3],
            counts[4]
        );
        Ok(())
    }

    /// Reads the host's rendering of a file where the host renders one, and the file as listed
    /// where it renders none or refuses the rendering.
    fn fetch_rendered(
        &self,
        agent: &ureq::Agent,
        renderer: Option<&HostRenderer>,
        address: &str,
        detail: &WantedDetail,
        worker: &mut AddressWorker,
    ) -> Result<Fetched> {
        let mut rendered = std::mem::take(&mut worker.rendered);
        let mut fetched = None;
        // A host renders no larger than the file is, so a rendering it refuses is asked for
        // smaller; a busy host is left to the caller, which asks again later.
        for step in 0.. {
            rendered.clear();
            if !renderer.is_some_and(|renderer| (renderer.render)(address, detail, step, &mut rendered)) {
                break;
            }
            match self.fetch_head(agent, &rendered, detail, worker) {
                Err(error) if is_refusal(&error) => {}
                outcome => {
                    fetched = Some(outcome);
                    break;
                }
            }
        }
        let fetched = fetched.unwrap_or_else(|| {
            rendered.clear();
            self.fetch_head(agent, address, detail, worker)
        });
        worker.rendered = rendered;
        fetched
    }

    /// Reads the file at an address into the worker's buffer as far as the detail reaches.
    fn fetch_head(
        &self,
        agent: &ureq::Agent,
        address: &str,
        detail: &WantedDetail,
        worker: &mut AddressWorker,
    ) -> Result<Fetched> {
        worker.head.clear();
        let mut reply = agent.get(address).header("Accept-Encoding", "identity").call()?;
        // An agent that follows no redirect answers with the redirect itself.
        let status = reply.status();
        if !status.is_success() {
            return Err(Refusal(format!("a reply of status {status}")).into());
        }
        let size = reply.body().content_length();
        worker.whole_bytes = size;
        let mut body = reply.body_mut().as_reader();
        let mut wanted = FIRST_READ_BYTES.min(detail.bytes);
        loop {
            let read = body.by_ref().take((wanted - worker.head.len()) as u64).read_to_end(&mut worker.head)?;
            worker.read += read as u64;
            worker.pace.wait(read);
            let Some(kind) = MediaKind::of(&worker.head) else {
                return Err(Refusal("neither a picture, a film nor a recording".into()).into());
            };
            if worker.head.len() < wanted {
                return Ok(Fetched { kind, is_whole: true });
            }
            // One byte past the ceiling tells a file of exactly that size from a larger one.
            if wanted > detail.bytes {
                return Err(Refusal(format!("more than {} bytes are wanted of it", detail.bytes)).into());
            }
            let next = match detail_reach(kind, &worker.head, size, detail, &worker.probed)? {
                DetailReach::Enough(end) => {
                    worker.head.truncate(end);
                    return Ok(Fetched { kind, is_whole: false });
                }
                DetailReach::Until(end) => end.min(detail.bytes),
                DetailReach::Whole => detail.bytes,
            };
            wanted = if next > wanted { next } else { detail.bytes + 1 };
        }
    }
}

fn fetch_source(fetcher: &Fetcher, named: &Named, pool: &mut fu::ThreadPool, footprint: &mut Footprint) -> Result<()> {
    let dataset = find_dataset(&named.name)?;
    ensure!(!dataset.sources.is_empty(), "{} has no source to fetch here; its file says where it lives", dataset.name);
    for source in dataset.sources {
        let wanted = match *source {
            Source::Hub { repository, revision, patterns } => {
                let taken = named.files.map_or(Taken::All, Taken::First);
                fetcher.hub_files(repository, revision, patterns, taken, &named.output, footprint)?
            }
            Source::Address { address, folder, size, sha256 } => {
                let sha256 = sha256.map(parse_sha256).transpose()?;
                vec![fetcher.url_file(address, &named.output.join(folder), size, sha256)?]
            }
            Source::AddressList { list, detail, connections_per_host } => {
                let download = dataset.download_folder(&named.output);
                let mut files = AddressedFiles::default();
                list(&download, &mut files)?;
                if let Some(addresses) = named.addresses {
                    let every = files.listed.len().div_ceil(addresses.get()).max(1);
                    let mut places = 0..files.listed.len();
                    files.listed.retain(|_| places.next().is_some_and(|place| place.is_multiple_of(every)));
                }
                let fetched = download.join("fetched");
                // The pool has no work while an address list is read, so its workers sleep.
                pool.sleep(10_000);
                let threads = named.connections.get();
                fetcher.fetch_addressed(
                    &files,
                    &detail,
                    connections_per_host,
                    &fetched,
                    named.bytes,
                    threads,
                    named.failed_again,
                    footprint,
                )?;
                continue;
            }
        };
        fetcher.fetch_all(&wanted, pool, footprint)?;
    }
    if dataset.sets.is_empty() {
        println!("{}: read as fetched", dataset.name);
    }
    for set in dataset.sets {
        let verb = match set.reader {
            Reader::Pictures { .. } => "pictures",
            Reader::Films(_) => "clips write",
            Reader::Pairs { .. } | Reader::Texts { .. } | Reader::Shards(_) => "pairs",
        };
        println!("{}: pack with `pack_downloads_into_shards {verb} {}`", dataset.name, set.name);
    }
    Ok(())
}

/// Rows in one arena: each row's rank, then its join value and its text side by side.
#[derive(Default)]
struct Kept {
    rows: Vec<Row>,
    arena: Vec<u8>,
}

/// A kept row; among the source's rows, `rank` is the place of the drawn row it matches.
struct Row {
    rank: u64,
    join_start: usize,
    text_start: usize,
    end: usize,
}

impl Kept {
    fn push(&mut self, rank: u64, join: &[u8], text: &[u8]) {
        let join_start = self.arena.len();
        self.arena.extend_from_slice(join);
        let text_start = self.arena.len();
        self.arena.extend_from_slice(text);
        self.rows.push(Row { rank, join_start, text_start, end: self.arena.len() });
    }

    fn join(&self, row: &Row) -> &[u8] {
        &self.arena[row.join_start..row.text_start]
    }

    fn text(&self, row: &Row) -> &[u8] {
        &self.arena[row.text_start..row.end]
    }

    fn clear(&mut self) {
        self.rows.clear();
        self.arena.clear();
    }
}

/// What one worker reuses from file to file, and the bytes it read.
#[derive(Default)]
struct SampleWorker {
    lowest: BinaryHeap<u64>,
    kept: Kept,
    read: u64,
    failures: Vec<anyhow::Error>,
}

/// What comparing two texts reuses: their folded letters, and the letters again as UTF-8.
#[derive(Default)]
struct Folding {
    shaped: Folded,
    source: Folded,
    shaped_letters: String,
    source_letters: String,
}

/// Keeps the `limit` lowest ranks in a heap whose top is the highest of them.
fn keep_lowest(lowest: &mut BinaryHeap<u64>, rank: u64, limit: usize) {
    if lowest.len() < limit {
        lowest.push(rank);
    } else if let Some(mut highest) = lowest.peek_mut()
        && rank < *highest
    {
        *highest = rank;
    }
}

/// A column's values as text: as Arrow stores them where they are text, else cast once per batch.
fn text_values(batch: &RecordBatch, name: &str) -> Result<ArrayRef> {
    let column = batch.column_by_name(name).with_context(|| format!("no column {name}"))?;
    Ok(match column.data_type() {
        DataType::Utf8 | DataType::LargeUtf8 | DataType::Utf8View => column.clone(),
        _ => cast(column, &DataType::Utf8)?,
    })
}

fn text_at(column: &ArrayRef, row: usize) -> Option<&str> {
    if column.is_null(row) {
        return None;
    }
    Some(match column.data_type() {
        DataType::Utf8 => column.as_string::<i32>().value(row),
        DataType::LargeUtf8 => column.as_string::<i64>().value(row),
        _ => column.as_string_view().value(row),
    })
}

/// Calls `visit` with each batch of the named columns of a Parquet file.
fn read_columns(
    path: &Path,
    names: &[&str],
    read: &mut u64,
    mut visit: impl FnMut(&RecordBatch) -> Result<()>,
) -> Result<()> {
    let builder = ParquetRecordBatchReaderBuilder::try_new(File::open(path)?)?;
    let chunks = builder.metadata().row_groups().iter().flat_map(|group| group.columns());
    let is_read = |name: Option<&String>| name.is_some_and(|name| names.contains(&name.as_str()));
    let bytes: i64 =
        chunks.filter(|chunk| is_read(chunk.column_path().parts().first())).map(|chunk| chunk.compressed_size()).sum();
    *read += u64::try_from(bytes)?;
    let mask = ProjectionMask::columns(builder.parquet_schema(), names.iter().copied());
    for batch in builder.with_projection(mask).build()? {
        visit(&batch?)?;
    }
    Ok(())
}

/// Calls `keep` with every row of a batch whose join value ranks at or below `threshold`.
fn keep_ranked(
    kept: &mut Kept,
    batch: &RecordBatch,
    [join, compare]: [&str; 2],
    threshold: u64,
    keep: impl Fn(&mut Kept, u64, &str, &str),
) -> Result<()> {
    let (joins, texts) = (text_values(batch, join)?, text_values(batch, compare)?);
    for row in 0..batch.num_rows() {
        let (Some(value), Some(text)) = (text_at(&joins, row), text_at(&texts, row)) else { continue };
        let rank = sz::hash(value, 0);
        if rank <= threshold {
            keep(kept, rank, value, text);
        }
    }
    Ok(())
}

/// Runs `visit` on every file on the pool, adds what the workers read to the footprint, and fails
/// with a failure of any.
fn for_each_file(
    pool: &mut fu::ThreadPool,
    workers: &mut [SampleWorker],
    paths: &[PathBuf],
    footprint: &mut Footprint,
    visit: impl Fn(&mut SampleWorker, &Path) -> Result<()> + Sync,
) -> Result<()> {
    fu::fold_with_scratch(
        pool,
        fu::ParallelRange::new(0..paths.len()),
        fu::DynamicScheduler,
        workers,
        |worker, at, _, _| {
            if let Err(error) = visit(worker, &paths[at]) {
                worker.failures.push(error.context(paths[at].display().to_string()));
            }
        },
    )?;
    footprint.read += workers.iter_mut().map(|worker| std::mem::take(&mut worker.read)).sum::<u64>();
    workers.iter_mut().find_map(|worker| worker.failures.pop()).map_or(Ok(()), Err)
}

/// Whether `shorter` and `longer` share a run of `run` bytes: any such run holds the middle of
/// `shorter` that every window of `run` bytes holds, so each place of that middle is grown
/// outwards.
fn has_common_run(shorter: &[u8], longer: &[u8], run: usize) -> bool {
    if run == 0 {
        return true;
    }
    let (middle_start, middle_end) = (shorter.len() - run, run);
    let middle = &shorter[middle_start..middle_end];
    let mut from = 0;
    while let Some(found) = sz::find(&longer[from..], middle) {
        let at = from + found;
        let before = shorter[..middle_start]
            .iter()
            .rev()
            .zip(longer[..at].iter().rev())
            .take_while(|(left, right)| left == right);
        let after =
            shorter[middle_end..].iter().zip(&longer[at + middle.len()..]).take_while(|(left, right)| left == right);
        if before.count() + middle.len() + after.count() >= run {
            return true;
        }
        from = at + 1;
    }
    false
}

/// Whether a shaped text lost letters of its source, or shares no run of 95% of the shorter text.
fn is_damaged(shaped: &str, source: &str, table: &FoldTable, folding: &mut Folding) -> bool {
    folding.shaped.refill(shaped, table);
    folding.source.refill(source, table);
    if folding.shaped.letters.len() * 100 < folding.source.letters.len() * 98 {
        return true;
    }
    for (folded, letters) in
        [(&folding.shaped, &mut folding.shaped_letters), (&folding.source, &mut folding.source_letters)]
    {
        letters.clear();
        letters.extend(folded.letters.iter().filter_map(|&letter| char::from_u32(letter)));
    }
    let (shaped, source) = (folding.shaped_letters.as_bytes(), folding.source_letters.as_bytes());
    let (shorter, longer) = if shaped.len() <= source.len() { (shaped, source) } else { (source, shaped) };
    !has_common_run(shorter, longer, (shorter.len() * 95).div_ceil(100))
}

/// Draws rows of the shaped copy by the rank of their join value, finds the same rows in the
/// source, and fails if more than 1% of those found are damaged.
fn sample(arguments: &Sample, table: &FoldTable, footprint: &mut Footprint, pool: &mut fu::ThreadPool) -> Result<()> {
    ensure!(arguments.rows > 0, "a sample of no rows");
    let shaped = parquet_and_tar_shards::find_shards(Path::new(""), std::slice::from_ref(&arguments.shaped))?;
    let source = parquet_and_tar_shards::find_shards(Path::new(""), std::slice::from_ref(&arguments.source))?;
    let (join, compare, limit) = (arguments.join.as_str(), arguments.compare.as_str(), arguments.rows);
    let mut workers: Vec<_> = (0..pool.threads_count()).map(|_| SampleWorker::default()).collect();

    for_each_file(pool, &mut workers, &shaped, footprint, |worker, path| {
        read_columns(path, &[join], &mut worker.read, |batch| {
            let joins = text_values(batch, join)?;
            for value in (0..batch.num_rows()).filter_map(|row| text_at(&joins, row)) {
                keep_lowest(&mut worker.lowest, sz::hash(value, 0), limit);
            }
            Ok(())
        })
    })?;
    let mut lowest = BinaryHeap::with_capacity(limit);
    for rank in workers.iter_mut().flat_map(|worker| worker.lowest.drain()) {
        keep_lowest(&mut lowest, rank, limit);
    }
    let threshold = *lowest.peek().context("the shaped copy has no rows")?;

    let columns = [join, compare];
    for_each_file(pool, &mut workers, &shaped, footprint, |worker, path| {
        read_columns(path, &columns, &mut worker.read, |batch| {
            keep_ranked(&mut worker.kept, batch, columns, threshold, |kept, rank, value, text| {
                kept.push(rank, value.as_bytes(), text.as_bytes())
            })
        })
    })?;
    let mut drawn = Kept::default();
    for worker in &mut workers {
        for row in &worker.kept.rows {
            drawn.push(row.rank, worker.kept.join(row), worker.kept.text(row));
        }
        worker.kept.clear();
    }
    let Kept { rows, arena } = &mut drawn;
    let join_of = |row: &Row| &arena[row.join_start..row.text_start];
    rows.sort_unstable_by(|left, right| left.rank.cmp(&right.rank).then_with(|| join_of(left).cmp(join_of(right))));
    rows.dedup_by(|later, earlier| join_of(later) == join_of(earlier));

    let drawn = &drawn;
    for_each_file(pool, &mut workers, &source, footprint, |worker, path| {
        read_columns(path, &columns, &mut worker.read, |batch| {
            keep_ranked(&mut worker.kept, batch, columns, threshold, |kept, rank, value, text| {
                let first = drawn.rows.partition_point(|row| row.rank < rank);
                let mut same = drawn.rows[first..].iter().take_while(|row| row.rank == rank);
                if let Some(at) = same.position(|row| drawn.join(row) == value.as_bytes()) {
                    kept.push((first + at) as u64, &[], text.as_bytes());
                }
            })
        })
    })?;

    let (mut compared, mut matched, mut damaged) = (vec![false; drawn.rows.len()], 0, 0);
    let mut folding = Folding::default();
    for worker in &workers {
        for row in &worker.kept.rows {
            let at = usize::try_from(row.rank)?;
            if std::mem::replace(&mut compared[at], true) {
                continue;
            }
            matched += 1;
            let (shaped, source) = (drawn.text(&drawn.rows[at]), worker.kept.text(row));
            if is_damaged(std::str::from_utf8(shaped)?, std::str::from_utf8(source)?, table, &mut folding) {
                damaged += 1;
                if damaged <= 5 {
                    println!("damaged\t{}", String::from_utf8_lossy(drawn.join(&drawn.rows[at])));
                }
            }
        }
    }
    ensure!(matched > 0, "no drawn row of the shaped copy is in the source");
    let share = 100.0 * damaged as f64 / matched as f64;
    let unmatched = drawn.rows.len() - matched;
    println!("sample\t{damaged} of {matched} rows damaged, {share:.2}%\t{unmatched} drawn rows not in the source");
    ensure!(damaged * 100 <= matched, "{share:.2}% of the rows are damaged, more than 1%");
    Ok(())
}

/// The footer of a Parquet file, read by two ranges from its end.
fn read_footer_at(
    fetcher: &Fetcher,
    address: &str,
    size: u64,
    worker: &mut FetchWorker,
) -> Result<ArrowReaderMetadata> {
    let tail = fetcher.range(address, size.checked_sub(8).context("no Parquet file")?, size, worker)?;
    let length = u64::from(u32::from_le_bytes(tail[..4].try_into()?));
    let start = (size - 8).checked_sub(length).context("a footer longer than its file")?;
    let footer = fetcher.range(address, start, size - 8, worker)?;
    let metadata = ParquetMetaDataReader::decode_metadata(&footer)?;
    Ok(ArrowReaderMetadata::try_new(Arc::new(metadata), Default::default())?)
}

fn fetch_rows(fetcher: &Fetcher, drawn: &Rows, pool: &mut fu::ThreadPool, footprint: &mut Footprint) -> Result<()> {
    let patterns = Patterns::new(&drawn.patterns)?;
    let (commit, listed) = fetcher.list_hub(&drawn.repository, &drawn.revision, &patterns, footprint)?;
    ensure!(!listed.is_empty(), "no file of {} at {} matches", drawn.repository, drawn.revision);
    let address = |file: usize| {
        let path = escape(&listed[file].path, Slashes::Kept);
        format!("{}/datasets/{}/resolve/{commit}/{path}", fetcher.hub, drawn.repository)
    };
    let share = fetcher.rate.map(|rate| (rate / pool.threads_count() as u64).max(1));
    let worker = || FetchWorker {
        buffer: Vec::new(),
        pace: Pace { share, due: Instant::now() },
        footprint: Footprint::start(),
        failures: Vec::new(),
    };
    let mut workers: Vec<_> = (0..pool.threads_count()).map(|_| (worker(), Vec::new())).collect();
    try_fold(pool, listed.len(), &mut workers, |(worker, footers), file| {
        let destination = fetcher.destination(&address(file))?;
        footers.push((file, read_footer_at(fetcher, &destination, listed[file].size, worker)?));
        Ok(())
    })?;
    let mut footers: Vec<_> = workers.iter_mut().flat_map(|(_, footers)| footers.drain(..)).collect();
    footers.sort_unstable_by_key(|(file, _)| *file);

    let mut groups = Vec::new();
    for (file, footer) in &footers {
        for (group, held) in footer.metadata().row_groups().iter().enumerate() {
            let place = rank(&[&listed[*file].path, &group.to_string()]);
            groups.push((place, *file, group, u64::try_from(held.num_rows())?));
        }
    }
    groups.sort_unstable();
    let mut held = 0;
    groups.retain(|&(.., rows)| {
        let is_taken = held < drawn.rows;
        held += if is_taken { rows } else { 0 };
        is_taken
    });
    let mut chosen = vec![Vec::new(); listed.len()];
    groups.iter().for_each(|&(_, file, group, _)| chosen[file].push(group));
    chosen.iter_mut().for_each(|groups| groups.sort_unstable());
    println!(
        "{} at {} is commit {commit}: {held} rows in {} row groups of {} files",
        drawn.repository,
        drawn.revision,
        groups.len(),
        chosen.iter().filter(|groups| !groups.is_empty()).count(),
    );

    let folder = drawn.output.join(repository_folder(&drawn.repository));
    try_fold(pool, listed.len(), &mut workers, |(worker, _), file| {
        let output = folder.join(&listed[file].path);
        if chosen[file].is_empty() || output.exists() {
            return Ok(());
        }
        let (address, footer) = (fetcher.destination(&address(file))?, &footers[file].1);
        let schema = footer.parquet_schema();
        let column = schema.columns().iter().position(|column| column.name() == drawn.column);
        let column = column.with_context(|| format!("no column {}", drawn.column))?;
        let mask = ProjectionMask::leaves(schema, [column]);
        fs::create_dir_all(output.parent().context("a file with no folder")?)?;
        let part = sibling(&output, "part");
        let mut writer: Option<ArrowWriter<File>> = None;
        for &group in &chosen[file] {
            let (start, length) = footer.metadata().row_group(group).column(column).byte_range();
            let bytes = fetcher.range(&address, start, start + length, worker)?;
            let window = Window { start, bytes, file_size: listed[file].size };
            let reader = ParquetRecordBatchReaderBuilder::new_with_metadata(window, footer.clone())
                .with_projection(mask.clone())
                .with_row_groups(vec![group])
                .build()?;
            for batch in reader {
                let batch = batch?;
                let writer = match &mut writer {
                    Some(writer) => writer,
                    none => none.insert(parquet_and_tar_shards::writer(File::create(&part)?, batch.schema(), 1000)?),
                };
                writer.write(&batch)?;
            }
        }
        writer.context("the drawn row groups hold no rows")?.close()?;
        worker.footprint.written += fs::metadata(&part)?.len();
        fs::rename(&part, &output)?;
        Ok(())
    })?;
    workers.iter().for_each(|(worker, _)| footprint.add(&worker.footprint));
    Ok(())
}

fn main() -> Result<()> {
    let arguments = Arguments::parse();
    let mut footprint = Footprint::start();
    let mut pool = worker_pools_and_footprint::spawn(arguments.threads)?;
    let connections = match &arguments.verb {
        Verb::Source(named) => named.connections.get(),
        _ => pool.threads_count(),
    };
    let fetcher = Fetcher::new(HUB, arguments.rate, connections);
    let outcome = match &arguments.verb {
        Verb::Source(named) => fetch_source(&fetcher, named, &mut pool, &mut footprint),
        Verb::Hub(hub) => fetcher
            .hub_files(&hub.repository, &hub.revision, &hub.patterns, hub.taken(), &hub.output, &mut footprint)
            .and_then(|wanted| fetcher.fetch_all(&wanted, &mut pool, &mut footprint)),
        Verb::Url(url) => fetcher
            .url_file(&url.address, &url.output, url.size, url.sha256)
            .and_then(|wanted| fetcher.fetch_all(std::slice::from_ref(&wanted), &mut pool, &mut footprint)),
        Verb::Rows(drawn) => fetch_rows(&fetcher, drawn, &mut pool, &mut footprint),
        Verb::Sample(arguments) => sample(arguments, &FoldTable::new(), &mut footprint, &mut pool),
    };
    footprint.print()?;
    outcome
}

#[cfg(test)]
mod tests {
    use std::io::{BufRead, BufReader};
    use std::net::{Shutdown, TcpListener, TcpStream};
    use std::sync::Arc;
    use std::sync::mpsc::{self, Receiver, Sender};

    use arrow::array::{Int64Array, StringArray};
    use arrow::datatypes::{Field, Schema};

    use super::*;

    /// How the test server answers: the request it cuts short, and the first one it refuses.
    #[derive(Clone, Copy)]
    struct Behaviour {
        cut: usize,
        refused_from: usize,
    }

    impl Default for Behaviour {
        fn default() -> Self {
            Self { cut: usize::MAX, refused_from: usize::MAX }
        }
    }

    type Served = Vec<(String, Vec<u8>, String)>;

    fn reply(stream: &mut TcpStream, status: &str, headers: &str, length: usize, body: &[u8]) {
        let head = format!("HTTP/1.1 {status}\r\nContent-Length: {length}\r\nConnection: close\r\n{headers}\r\n");
        _ = stream.write_all(head.as_bytes()).and_then(|()| stream.write_all(body));
        _ = stream.shutdown(Shutdown::Both);
    }

    /// Answers the server's request number `request`, and sends the range it asks for before the
    /// reply, so that every range a finished fetch asked for is in the receiver.
    fn answer(
        mut stream: TcpStream,
        served: &Served,
        behaviour: Behaviour,
        request: usize,
        asked: &Sender<(usize, usize)>,
    ) {
        let mut reader = BufReader::new(stream.try_clone().unwrap());
        let (mut line, mut range) = (String::new(), None);
        reader.read_line(&mut line).unwrap();
        let path = line.split(' ').nth(1).unwrap().to_string();
        loop {
            let mut header = String::new();
            if reader.read_line(&mut header).unwrap() == 0 || header == "\r\n" {
                break;
            }
            if let Some(value) = header.to_ascii_lowercase().trim().strip_prefix("range: bytes=") {
                let (start, end) = value.split_once('-').unwrap();
                range = Some((start.parse::<usize>().unwrap(), end.parse::<usize>().unwrap() + 1));
            }
        }
        let Some((_, body, headers)) = served.iter().find(|(served_path, _, _)| *served_path == path) else {
            return reply(&mut stream, "404 Not Found", "", 0, b"");
        };
        let Some((start, end)) = range else { return reply(&mut stream, "200 OK", headers, body.len(), body) };
        let end = end.min(body.len());
        _ = asked.send((start, end));
        if request >= behaviour.refused_from {
            return reply(&mut stream, "403 Forbidden", "", 0, b"");
        }
        let headers = format!("{headers}Content-Range: bytes {start}-{}/{}\r\n", end - 1, body.len());
        let sent = if request == behaviour.cut { start.midpoint(end) } else { end };
        reply(&mut stream, "206 Partial Content", &headers, end - start, &body[start..sent]);
    }

    /// Serves the files that `served` lists for the server's own address, by path and with ranges,
    /// one request at a time, and returns the receiver of the ranges it is asked for.
    fn serve(served: impl FnOnce(&str) -> Served, behaviour: Behaviour) -> (String, Receiver<(usize, usize)>) {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let address = format!("http://{}", listener.local_addr().unwrap());
        let served = served(&address);
        let (asked, receiver) = mpsc::channel();
        std::thread::spawn(move || {
            for (request, stream) in listener.incoming().enumerate() {
                answer(stream.unwrap(), &served, behaviour, request, &asked);
            }
        });
        (address, receiver)
    }

    fn bytes(count: u32) -> Vec<u8> {
        (0..count).map(|at| (at.wrapping_mul(2_654_435_761) >> 13) as u8).collect()
    }

    fn fetcher(hub: &str) -> Fetcher {
        Fetcher { token: None, wikimedia_agent: None, range: 4096, ..Fetcher::new(hub, None, 4) }
    }

    fn pool(threads: usize) -> fu::ThreadPool {
        worker_pools_and_footprint::spawn(NonZeroUsize::new(threads)).unwrap()
    }

    /// A progressive JPEG of the given sides, whose pixels do not compress to nothing.
    fn progressive_picture(width: usize, height: usize) -> Vec<u8> {
        let pixels: Vec<u8> = (0..3 * width * height).map(|at| (at * at / 7) as u8).collect();
        let mut encoder = turbojpeg::Compressor::new().unwrap();
        encoder.set_quality(90).unwrap();
        encoder.set_progressive(true).unwrap();
        let image = turbojpeg::Image {
            pixels: pixels.as_slice(),
            width,
            pitch: 3 * width,
            height,
            format: turbojpeg::PixelFormat::RGB,
        };
        encoder.compress_to_vec(image).unwrap()
    }

    #[test]
    fn a_picture_is_read_whole_unless_it_is_longer_than_the_bytes_wanted() {
        let picture = progressive_picture(1200, 900);
        let (address, _) =
            serve(|_| vec![("/picture.jpg".into(), picture.clone(), String::new())], Behaviour::default());
        let folder = tempfile::tempdir().unwrap();
        let fetcher = fetcher(&address);
        let mut worker = AddressWorker::new(folder.path(), 0, 1, None, None).unwrap();
        let wanted = |bytes: usize| WantedDetail { pixels: 500_000, seconds: f64::INFINITY, bytes };
        let address = format!("{address}/picture.jpg");
        // A progressive picture above the wanted pixels still comes whole: its first scans alone
        // are too coarse.
        let fetched = fetcher.fetch_head(&fetcher.agent, &address, &wanted(64 << 20), &mut worker).unwrap();
        assert!(fetched.is_whole && worker.head == picture);
        assert!(fetcher.fetch_head(&fetcher.agent, &address, &wanted(picture.len() - 1), &mut worker).is_err());
        assert!(fetcher.fetch_head(&fetcher.agent, &address, &wanted(picture.len()), &mut worker).unwrap().is_whole);
    }

    #[test]
    fn a_rerun_numbers_past_an_archive_without_a_table_and_fetches_a_name_once() {
        let picture = progressive_picture(40, 30);
        let served = ["/first.jpg", "/second.jpg"].map(|path| (path.to_string(), picture.clone(), String::new()));
        let (address, _) = serve(|_| served.into(), Behaviour::default());
        let folder = tempfile::tempdir().unwrap();
        fs::write(folder.path().join("fetched-000000.tar"), b"cut by a kill").unwrap();
        let mut files = AddressedFiles::default();
        ["first", "second"].iter().for_each(|path| files.push(&format!("{address}/{path}.jpg"), "one-name"));
        let wanted = WantedDetail { pixels: 500_000, seconds: f64::INFINITY, bytes: 64 << 20 };
        let (one, mut footprint) = (NonZeroUsize::MIN, Footprint::start());
        let fetcher = fetcher(&address);
        fetcher.fetch_addressed(&files, &wanted, one, folder.path(), None, 1, false, &mut footprint).unwrap();
        let mut fetched = Vec::new();
        read_columns(&folder.path().join("fetched-000001.parquet"), &["address"], &mut 0, |batch| {
            fetched.extend(text_values(batch, "address")?.as_string::<i32>().iter().flatten().map(str::to_string));
            Ok(())
        })
        .unwrap();
        assert_eq!(fetched, [format!("{address}/first.jpg")]);
    }

    #[test]
    fn a_host_gets_no_more_lanes_than_its_connections_and_every_address_one() {
        let mut files = AddressedFiles::default();
        for at in 0..10 {
            files.push(&format!("https://Many.example/{at}.jpg"), "many");
        }
        files.push("https://few.example/0.jpg", "few");
        files.push("https://user@many.example:8080/last.jpg#few.example", "many");
        let mut open: Vec<(&str, &AddressedFile)> =
            files.listed.iter().map(|file| (host_name(files.text(&file.address)), file)).collect();
        open.sort_by(|left, right| compare_hosts(left.0, right.0));
        let lanes = lanes_by_host(&open, NonZeroUsize::new(4).unwrap());
        let lanes_of =
            |host: &str| lanes.iter().filter(|lane| open[lane.places.start].0.eq_ignore_ascii_case(host)).count();
        assert_eq!((lanes_of("many.example"), lanes_of("few.example")), (4, 1));
        assert_eq!(lanes.iter().map(|lane| lane.places.len()).sum::<usize>(), 12);
    }

    #[test]
    fn the_contact_goes_to_the_one_host_and_to_no_name_that_resembles_it() {
        let with_contact =
            Fetcher { wikimedia_agent: Some(ureq::Agent::new_with_defaults()), ..fetcher("http://hub.example") };
        let gets_contact = |address: &str| {
            std::ptr::eq(with_contact.agent_of(host_name(address)), with_contact.wikimedia_agent.as_ref().unwrap())
        };
        assert!(gets_contact("https://upload.wikimedia.org/wikipedia/commons/a/ab/File.jpg"));
        assert!(gets_contact("https://UPLOAD.Wikimedia.org:443/wikipedia/commons/a/ab/File.jpg"));
        for other in [
            "https://notupload.wikimedia.org/file.jpg",
            "https://commons.wikimedia.org/file.jpg",
            "https://upload.wikimedia.org.example/file.jpg",
            "https://example.org/#upload.wikimedia.org",
            "https://upload.wikimedia.org@example.org/file.jpg",
            "https://example.org/?host=upload.wikimedia.org",
        ] {
            assert!(!gets_contact(other), "{other}");
        }
    }

    #[test]
    fn a_rendering_is_asked_under_the_wanted_pixels() {
        let wanted = WantedDetail { pixels: 2_000_000, seconds: 30.0, bytes: 64 << 20 };
        let root = "https://upload.wikimedia.org/wikipedia/commons";
        let mut rendered = String::new();
        assert!(render_wikimedia(&format!("{root}/a/ab/Bridge.JPG"), &wanted, 0, &mut rendered));
        assert_eq!(rendered, format!("{root}/thumb/a/ab/Bridge.JPG/1280px-Bridge.JPG"));
        rendered.clear();
        assert!(render_wikimedia(&format!("{root}/c/cd/Walk.webm"), &wanted, 1, &mut rendered));
        assert_eq!(rendered, format!("{root}/transcoded/c/cd/Walk.webm/Walk.webm.480p.vp9.webm"));
        assert!(!render_wikimedia(&format!("{root}/c/cd/Walk.webm"), &wanted, 4, &mut rendered));
        rendered.clear();
        assert!(!render_wikimedia(
            &format!("{root}/thumb/a/ab/Bridge.JPG/330px-Bridge.JPG"),
            &wanted,
            0,
            &mut rendered
        ));
        assert!(!render_wikimedia(&format!("{root}/e/ef/Song.ogg"), &wanted, 0, &mut rendered));
    }

    #[test]
    fn a_rerun_fetches_only_the_ranges_its_journal_lacks() {
        let content = bytes(40_000);
        let served = |_: &str| -> Served { vec![("/file.bin".into(), content.clone(), "ETag: \"one\"\r\n".into())] };
        // The probe and four of the ten ranges are answered.
        let (refusing, _) = serve(served, Behaviour { refused_from: 5, ..Behaviour::default() });
        let (folder, mut footprint, mut pool) = (tempfile::tempdir().unwrap(), Footprint::start(), pool(3));
        let fetcher = fetcher(&refusing);
        let sha256 = Some(sz::SHA256::hash(&content));
        let wanted = fetcher.url_file(&format!("{refusing}/file.bin"), folder.path(), Some(40_000), sha256).unwrap();
        assert!(fetcher.fetch_all(std::slice::from_ref(&wanted), &mut pool, &mut footprint).is_err());
        assert!(!wanted.path.exists());

        // A journal names its file by size and version alone, so another server resumes the part.
        let (address, asked) = serve(served, Behaviour::default());
        let wanted = fetcher.url_file(&format!("{address}/file.bin"), folder.path(), Some(40_000), sha256).unwrap();
        fetcher.fetch_all(std::slice::from_ref(&wanted), &mut pool, &mut footprint).unwrap();
        assert_eq!(fs::read(&wanted.path).unwrap(), content);
        assert_eq!(asked.try_iter().count(), 1 + 6);
        assert!(!sibling(&wanted.path, "part").exists() && !sibling(&wanted.path, "journal").exists());
    }

    #[test]
    fn a_reply_cut_short_is_asked_again_from_where_it_stopped() {
        let content = bytes(8192);
        let (address, asked) = serve(
            |_| vec![("/file.bin".into(), content.clone(), String::new())],
            Behaviour { cut: 1, ..Behaviour::default() },
        );
        let (folder, mut footprint, mut pool) = (tempfile::tempdir().unwrap(), Footprint::start(), pool(1));
        let fetcher = fetcher(&address);
        let wanted = fetcher.url_file(&format!("{address}/file.bin"), folder.path(), None, None).unwrap();
        fetcher.fetch_all(std::slice::from_ref(&wanted), &mut pool, &mut footprint).unwrap();
        assert_eq!(fs::read(&wanted.path).unwrap(), content);
        let asked: Vec<_> = asked.try_iter().collect();
        let (cut, again) = (asked[1], asked[2]);
        assert_eq!((asked.len(), again), (4, (cut.0 + 2048, cut.1)));
        let record = fs::read_to_string(sibling(&wanted.path, "sha256")).unwrap();
        assert_eq!(parse_sha256(&record[..64]).unwrap(), sz::SHA256::hash(&content));
    }

    #[test]
    fn a_file_whose_digest_differs_from_its_source_is_never_named() {
        let content = bytes(10_000);
        let (address, _) = serve(|_| vec![("/file.bin".into(), content.clone(), String::new())], Behaviour::default());
        let (folder, mut footprint, mut pool) = (tempfile::tempdir().unwrap(), Footprint::start(), pool(2));
        let fetcher = fetcher(&address);
        let other = Some(sz::SHA256::hash(b"another file"));
        let wanted = fetcher.url_file(&format!("{address}/file.bin"), folder.path(), None, other).unwrap();
        assert!(fetcher.fetch_all(std::slice::from_ref(&wanted), &mut pool, &mut footprint).is_err());
        assert!(!wanted.path.exists() && !sibling(&wanted.path, "sha256").exists());
        assert!(!sibling(&wanted.path, "journal").exists());
    }

    #[test]
    fn a_file_found_without_a_record_is_hashed_instead_of_fetched_and_kept_only_if_it_matches() {
        let content = bytes(10_000);
        let (address, asked) =
            serve(|_| vec![("/file.bin".into(), content.clone(), String::new())], Behaviour::default());
        let (folder, mut footprint, mut pool) = (tempfile::tempdir().unwrap(), Footprint::start(), pool(2));
        let fetcher = fetcher(&address);
        let sha256 = Some(sz::SHA256::hash(&content));
        let address = format!("{address}/file.bin");
        let kept = fetcher.url_file(&address, &folder.path().join("kept"), None, sha256).unwrap();
        let refused = fetcher.url_file(&address, &folder.path().join("refused"), None, sha256).unwrap();
        let other: Vec<u8> = content.iter().rev().copied().collect();
        for (wanted, found) in [(&kept, &content), (&refused, &other)] {
            fs::create_dir_all(wanted.path.parent().unwrap()).unwrap();
            fs::write(&wanted.path, found).unwrap();
        }
        fetcher.fetch_all(std::slice::from_ref(&kept), &mut pool, &mut footprint).unwrap();
        assert!(sibling(&kept.path, "sha256").exists());
        assert!(fetcher.fetch_all(std::slice::from_ref(&refused), &mut pool, &mut footprint).is_err());
        assert_eq!(fs::read(&refused.path).unwrap(), other);
        assert!(!sibling(&refused.path, "sha256").exists() && !sibling(&refused.path, "part").exists());
        // Only the two probes: no range of either file was asked for.
        assert_eq!(asked.try_iter().count(), 2);
    }

    #[test]
    fn a_hub_listing_is_followed_across_pages_and_only_matching_files_are_fetched() {
        let (first, second, notes) = (bytes(5000), bytes(7000), b"notes".to_vec());
        let listed = |path: &str, content: &[u8]| {
            let digest = sz::SHA256::hash(content);
            format!(
                r#"{{"type":"file","path":"{path}","size":{},"oid":"x","lfs":{{"oid":"{}"}}}}"#,
                content.len(),
                Hex(&digest)
            )
        };
        let (address, _) = serve(
            |address| {
                let tree = "/api/datasets/owner/set/tree/c0ffee?recursive=true";
                let link = format!("Link: <{address}{tree}&cursor=2>; rel=\"next\"\r\n");
                let resolved = |path: &str| format!("/datasets/owner/set/resolve/c0ffee/{path}");
                vec![
                    (
                        "/api/datasets/owner/set/revision/refs%2Fconvert%2Fparquet".into(),
                        br#"{"sha":"c0ffee"}"#.to_vec(),
                        String::new(),
                    ),
                    (
                        tree.into(),
                        format!(r#"[{{"type":"directory","path":"data"}},{}]"#, listed("data/a.parquet", &first))
                            .into(),
                        link,
                    ),
                    (
                        format!("{tree}&cursor=2"),
                        format!(
                            r#"[{{"type":"file","path":"README.md","size":5,"oid":"y"}},{}]"#,
                            listed("data/b.parquet", &second)
                        )
                        .into(),
                        String::new(),
                    ),
                    (resolved("data/a.parquet"), first.clone(), String::new()),
                    (resolved("data/b.parquet"), second.clone(), String::new()),
                    (resolved("README.md"), notes.clone(), String::new()),
                ]
            },
            Behaviour::default(),
        );
        let (folder, mut footprint, mut pool) = (tempfile::tempdir().unwrap(), Footprint::start(), pool(2));
        let fetcher = fetcher(&address);
        let wanted = fetcher
            .hub_files("owner/set", "refs/convert/parquet", &["*.parquet"], Taken::All, folder.path(), &mut footprint)
            .unwrap();
        fetcher.fetch_all(&wanted, &mut pool, &mut footprint).unwrap();
        let landed = folder.path().join("owner--set/data");
        assert_eq!(fs::read(landed.join("a.parquet")).unwrap(), first);
        assert_eq!(fs::read(landed.join("b.parquet")).unwrap(), second);
        assert!(!folder.path().join("owner--set/README.md").exists());
        let drawn = fetcher
            .hub_files(
                "owner/set",
                "refs/convert/parquet",
                &["*.parquet"],
                Taken::Drawn(1),
                folder.path(),
                &mut footprint,
            )
            .unwrap();
        assert_eq!(drawn.len(), 1);
        let first = ["data/a.parquet", "data/b.parquet"].into_iter().min_by_key(|path| rank(&[path])).unwrap();
        assert_eq!(drawn[0].path, folder.path().join("owner--set").join(first));
    }

    #[test]
    fn rows_are_drawn_a_row_group_at_a_time_by_the_rank_of_its_place() {
        let texts: Vec<String> = (0..6).map(|at| format!("document number {at}")).collect();
        let ids = Arc::new(Int64Array::from_iter_values(0..6)) as ArrayRef;
        let column = Arc::new(StringArray::from_iter_values(&texts)) as ArrayRef;
        let batch = RecordBatch::try_from_iter([("id", ids), ("text", column)]).unwrap();
        let mut file = Vec::new();
        let properties = parquet_and_tar_shards::properties(2).unwrap();
        let mut writer = ArrowWriter::try_new(&mut file, batch.schema(), Some(properties)).unwrap();
        writer.write(&batch).unwrap();
        writer.close().unwrap();
        let (address, _) = serve(
            |_| {
                vec![
                    ("/api/datasets/owner/set/revision/main".into(), br#"{"sha":"c0ffee"}"#.to_vec(), String::new()),
                    (
                        "/api/datasets/owner/set/tree/c0ffee?recursive=true".into(),
                        format!(r#"[{{"type":"file","path":"a.parquet","size":{},"oid":"x"}}]"#, file.len())
                            .into_bytes(),
                        String::new(),
                    ),
                    ("/datasets/owner/set/resolve/c0ffee/a.parquet".into(), file.clone(), String::new()),
                ]
            },
            Behaviour::default(),
        );
        let folder = tempfile::tempdir().unwrap();
        let drawn = Rows {
            repository: "owner/set".into(),
            revision: "main".into(),
            patterns: vec!["*.parquet".into()],
            rows: 3,
            column: "text".into(),
            output: folder.path().into(),
        };
        fetch_rows(&fetcher(&address), &drawn, &mut pool(2), &mut Footprint::start()).unwrap();

        let mut groups = [0, 1, 2];
        groups.sort_by_key(|group: &usize| rank(&["a.parquet", &group.to_string()]));
        let mut groups = groups[..2].to_vec();
        groups.sort();
        let expected: Vec<_> = groups.iter().flat_map(|&group| &texts[2 * group..2 * group + 2]).collect();
        let written = File::open(folder.path().join("owner--set/a.parquet")).unwrap();
        let reader = ParquetRecordBatchReaderBuilder::try_new(written).unwrap().build().unwrap();
        let mut read = Vec::new();
        for batch in reader {
            let batch = batch.unwrap();
            assert_eq!(batch.num_columns(), 1);
            let column = batch.column(0).as_string::<i32>();
            read.extend(column.iter().map(|text| text.unwrap().to_string()));
        }
        assert_eq!(read.iter().collect::<Vec<_>>(), expected);
    }

    #[test]
    fn a_text_that_lost_a_word_is_damaged_and_one_that_lost_only_spacing_is_not() {
        let (table, mut folding) = (FoldTable::new(), Folding::default());
        let source = "Each answer keeps its words in order, ".repeat(12) + "and its end stays too.";
        assert!(!is_damaged(&source.to_uppercase().replace(", ", " ; "), &source, &table, &mut folding));
        // Five letters of 377 keep the letters above 98%, but no run is 95% of the text.
        let mut words: Vec<_> = source.split(' ').collect();
        words.remove(words.len() / 2);
        assert!(is_damaged(&words.join(" "), &source, &table, &mut folding));
        assert!(is_damaged(&source[..source.len() / 2], &source, &table, &mut folding));
    }

    #[test]
    fn a_sample_fails_a_shaped_copy_with_more_than_one_percent_damaged() {
        let folder = tempfile::tempdir().unwrap();
        let write = |name: &str, damaged_every: i64| {
            let schema = Arc::new(Schema::new(vec![
                Field::new("id", DataType::Int64, false),
                Field::new("body", DataType::Utf8, false),
            ]));
            let ids = Int64Array::from_iter_values(0..300);
            let bodies = StringArray::from_iter_values(ids.values().iter().map(|&id| {
                let body = format!("The answer to question {id} reads as it was written, word for word, to its end.");
                if damaged_every > 0 && id % damaged_every == 0 {
                    body.replace("written, word for", "written")
                } else {
                    body
                }
            }));
            let batch = RecordBatch::try_new(schema.clone(), vec![Arc::new(ids), Arc::new(bodies)]).unwrap();
            let mut writer =
                parquet_and_tar_shards::writer(File::create(folder.path().join(name)).unwrap(), schema, 100).unwrap();
            writer.write(&batch).unwrap();
            writer.close().unwrap();
        };
        write("source.parquet", 0);
        write("clean.parquet", 0);
        write("damaged.parquet", 10);
        let (table, mut footprint, mut pool) = (FoldTable::new(), Footprint::start(), pool(2));
        let sample_of = |shaped: &str| Sample {
            shaped: folder.path().join(shaped).display().to_string(),
            source: folder.path().join("source.parquet").display().to_string(),
            join: "id".into(),
            compare: "body".into(),
            rows: 200,
        };
        sample(&sample_of("clean.parquet"), &table, &mut footprint, &mut pool).unwrap();
        assert!(sample(&sample_of("damaged.parquet"), &table, &mut footprint, &mut pool).is_err());
    }
}
