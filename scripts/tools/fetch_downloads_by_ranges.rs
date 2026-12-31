//! Fetches the files of a source by ranges that a rerun resumes, names each file only once its
//! bytes are the ones the source names, and compares a shaped copy with its source by a sample.
//!
//! File: scripts/tools/fetch_downloads_by_ranges.rs
//! Author: Ash Vardanian
//! Date: July 5, 2026

use std::collections::BinaryHeap;
use std::fmt::{self, Write as _};
use std::fs::{self, File, OpenOptions};
use std::io::{ErrorKind, Read, Write};
use std::num::NonZeroUsize;
use std::os::unix::fs::FileExt;
use std::path::{Component, Path, PathBuf};
use std::time::{Duration, Instant};

use anyhow::{Context, Result, bail, ensure};
use arrow::array::{Array, ArrayRef, AsArray, RecordBatch};
use arrow::compute::cast;
use arrow::datatypes::DataType;
use clap::{Args, Parser, Subcommand};
use corpus_tools::library::downloads_and_row_readers::repository_folder;
use corpus_tools::library::parquet_and_tar_shards;
use corpus_tools::library::text_columns_and_folding::{FoldTable, Folded};
use corpus_tools::library::worker_pools_and_footprint::{self, Footprint};
use forkunion as fu;
use parquet::arrow::ProjectionMask;
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
use stringzilla as sz;

use corpus_tools::datasets::find_dataset;
use corpus_tools::library::downloads_and_row_readers::{Reader, Source};

const HUB: &str = "https://huggingface.co";
/// Bytes one task fetches, and so the most a rerun fetches again of what a run left unfinished.
const RANGE: u64 = 64 << 20;
/// Bytes a worker receives, writes or hashes at a time.
const BUFFER: usize = 8 << 20;
/// Attempts in a row that receive nothing before a range is given up.
const ATTEMPTS: u32 = 8;
const FIRST_WAIT: Duration = Duration::from_millis(500);
const LAST_WAIT: Duration = Duration::from_secs(60);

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

/// What every fetch shares: the connections, and the rate that its workers split.
struct Fetcher {
    agent: ureq::Agent,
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
    fn new(hub: &str, rate: Option<u64>) -> Self {
        let agent = ureq::Agent::config_builder()
            .timeout_connect(Some(Duration::from_secs(30)))
            .timeout_recv_response(Some(Duration::from_secs(60)))
            .timeout_recv_body(Some(Duration::from_secs(600)))
            .user_agent("corpus-tools-fetch")
            .build()
            .new_agent();
        let token = std::env::var("HF_TOKEN").ok().map(|token| format!("Bearer {token}"));
        Self { agent, hub: hub.to_string(), token, rate, range: RANGE }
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
        files: Option<usize>,
        output: &Path,
        footprint: &mut Footprint,
    ) -> Result<Vec<Wanted>> {
        let (commit, mut listed) = self.list_hub(repository, revision, &Patterns::new(patterns)?, footprint)?;
        ensure!(!listed.is_empty(), "no file of {repository} at {revision} matches");
        listed.truncate(files.unwrap_or(usize::MAX));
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

fn fetch_source(fetcher: &Fetcher, named: &Named, pool: &mut fu::ThreadPool, footprint: &mut Footprint) -> Result<()> {
    let dataset = find_dataset(&named.name)?;
    ensure!(!dataset.sources.is_empty(), "{} has no source to fetch here; its file says where it lives", dataset.name);
    for source in dataset.sources {
        let wanted = match *source {
            Source::Hub { repository, revision, patterns } => {
                fetcher.hub_files(repository, revision, patterns, named.files, &named.output, footprint)?
            }
            Source::Address { address, folder, size, sha256 } => {
                let sha256 = sha256.map(parse_sha256).transpose()?;
                vec![fetcher.url_file(address, &named.output.join(folder), size, sha256)?]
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
            Reader::Pairs { .. } | Reader::Shards(_) => "pairs",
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
        let rank = sz::hash(value);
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
                keep_lowest(&mut worker.lowest, sz::hash(value), limit);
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

fn main() -> Result<()> {
    let arguments = Arguments::parse();
    let mut footprint = Footprint::start();
    let mut pool = worker_pools_and_footprint::spawn(arguments.threads)?;
    let fetcher = Fetcher::new(HUB, arguments.rate);
    let outcome = match &arguments.verb {
        Verb::Source(named) => fetch_source(&fetcher, named, &mut pool, &mut footprint),
        Verb::Hub(hub) => fetcher
            .hub_files(&hub.repository, &hub.revision, &hub.patterns, hub.files, &hub.output, &mut footprint)
            .and_then(|wanted| fetcher.fetch_all(&wanted, &mut pool, &mut footprint)),
        Verb::Url(url) => fetcher
            .url_file(&url.address, &url.output, url.size, url.sha256)
            .and_then(|wanted| fetcher.fetch_all(std::slice::from_ref(&wanted), &mut pool, &mut footprint)),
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
        Fetcher { token: None, range: 4096, ..Fetcher::new(hub, None) }
    }

    fn pool(threads: usize) -> fu::ThreadPool {
        worker_pools_and_footprint::spawn(NonZeroUsize::new(threads)).unwrap()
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
            .hub_files("owner/set", "refs/convert/parquet", &["*.parquet"], None, folder.path(), &mut footprint)
            .unwrap();
        fetcher.fetch_all(&wanted, &mut pool, &mut footprint).unwrap();
        let landed = folder.path().join("owner--set/data");
        assert_eq!(fs::read(landed.join("a.parquet")).unwrap(), first);
        assert_eq!(fs::read(landed.join("b.parquet")).unwrap(), second);
        assert!(!folder.path().join("owner--set/README.md").exists());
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
