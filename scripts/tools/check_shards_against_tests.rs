//! Checks training shards against the frozen tests by their texts, their pictures and the keys of
//! their pictures, records the rows found, and profiles what the texts of shards hold.
//!
//! File: scripts/tools/check_shards_against_tests.rs
//! Author: Ash Vardanian
//! Date: July 5, 2026

use std::cmp::Reverse;
use std::collections::hash_map::{self, HashMap};
use std::collections::{BTreeMap, BTreeSet, BinaryHeap, HashSet};
use std::ffi::OsString;
use std::fmt;
use std::fs::{self, File, OpenOptions};
use std::io::Write;
use std::num::NonZeroUsize;
use std::ops::Range;
use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;
use std::vec::Drain;

use anyhow::{Context, Result, ensure};
use arrow::array::{Array, ArrayRef, AsArray, RecordBatch};
use arrow::compute::cast;
use arrow::datatypes::{DataType, Field, FieldRef, UInt64Type};
use arrow::error::ArrowError;
use clap::{Args, Parser, Subcommand};
use corpus_tools::library::row_keys_and_fingerprints::{self, KeyForm, Keys};
use corpus_tools::library::text_columns_and_folding::{
    self, FoldTable, Folded, TextColumn, TextRows, count_letters, numbers,
};
use corpus_tools::library::{parquet_and_tar_shards, worker_pools_and_footprint};
use forkunion as fu;
use numkong as nk;
use parquet::arrow::ProjectionMask;
use parquet::arrow::arrow_reader::{ArrowReaderMetadata, ParquetRecordBatchReaderBuilder};
use parquet::errors::ParquetError;
use stringzilla as sz;
use turbojpeg::{Compressor, Decompressor, Image, PixelFormat, ScalingFactor, Subsamp};

#[derive(Parser)]
#[command(about = "Checks training shards against the frozen tests, records the rows found, and profiles texts")]
struct Arguments {
    #[command(subcommand)]
    verb: Verb,
    /// Workers of `text`, `pictures` and `keys`; by default one per core the process may run on
    #[arg(long, global = true)]
    threads: Option<NonZeroUsize>,
}

#[derive(Subcommand)]
enum Verb {
    /// Finds the training rows that hold a text of a frozen test, near copies included
    Text(TextArguments),
    /// Finds the training pictures that are a picture of a frozen test, resized, re-encoded or
    /// lightly cropped
    Pictures(PictureArguments),
    /// Finds the training rows whose picture is also in a test split of their own set, by the key
    /// both have
    Keys(KeyArguments),
    /// Checks the lists a rekey wrote: the rows of each against its source and the rekey's log, and
    /// the key of each row against its shard's
    Lists(ListArguments),
    /// Adds the rows of new lists to the end of the record of every row that held a test
    Record(RecordArguments),
    /// Prints what the text columns of some shards hold: how long their texts are, how many of
    /// them are distinct, which repeat most, and ten of them drawn at random
    Profile(ProfileArguments),
}

#[derive(Args)]
struct TextArguments {
    /// Globs of training shards under the root, as `mr-tydi/**/*.parquet`
    #[arg(required = true)]
    shards: Vec<String>,
    /// Folder of the training sets, whose first level names the dataset
    #[arg(long)]
    root: PathBuf,
    /// Folder for `<dataset>.tsv`, the rows to cut, `rare/<dataset>.tsv`, more of them once every
    /// dataset is read, and `weak/<dataset>.tsv`; a dataset that has its file is left out
    #[arg(long)]
    output: PathBuf,
    #[arg(long, value_delimiter = ',', default_value = DEFAULT_TESTS)]
    tests: Vec<String>,
    /// Folder of the frozen tests
    #[arg(long)]
    evals: PathBuf,
    /// Folder of the MIRACL corpora, which part a passage's title from its text
    #[arg(long)]
    miracl_sources: PathBuf,
    /// The record of every row found so far, as `overlap-keys.tsv`, which gains the rows to cut of
    /// each dataset
    #[arg(long)]
    record: Option<PathBuf>,
}

#[derive(Args)]
struct PictureArguments {
    /// Globs of training shards under the root, as `open-images/*/train/*.parquet`
    #[arg(required = true)]
    shards: Vec<String>,
    /// Folder of the training sets, whose first level names the dataset
    #[arg(long)]
    root: PathBuf,
    /// Folder for `<dataset>.tsv`, the rows to cut, and `borderline/<dataset>.tsv`; a dataset that
    /// has its file is left out
    #[arg(long)]
    output: PathBuf,
    /// Folders of tests, each holding `test/*.parquet`
    #[arg(long, value_delimiter = ',', required_unless_present_any = ["control", "own_tests"])]
    tests: Vec<PathBuf>,
    /// Instead of tests, look for the same pictures, whole, in these test shards of the set itself
    #[arg(long, num_args = 1..)]
    own_tests: Vec<String>,
    /// Instead of tests, look for altered copies of this many of the training pictures
    #[arg(long)]
    control: Option<usize>,
    /// The record of every row found so far, which gains the rows to cut of each dataset
    #[arg(long)]
    record: Option<PathBuf>,
}

#[derive(Args)]
struct KeyArguments {
    /// Glob of training shards under the root, all of one dataset
    train: String,
    /// Globs of the test shards
    #[arg(required = true)]
    tests: Vec<String>,
    #[arg(long)]
    root: PathBuf,
    /// Folder for `<dataset>.tsv`, the rows to cut
    #[arg(long)]
    output: PathBuf,
}

#[derive(Args)]
struct ListArguments {
    /// The folder the lists' shards are under, as the bucket's mount
    #[arg(long)]
    root: PathBuf,
    /// The rekey's log, whose line for each list names the list it read and counts its rows
    #[arg(long)]
    listing: PathBuf,
    /// Lists the rekey wrote, tab-separated with a header or Parquet
    #[arg(required = true)]
    lists: Vec<PathBuf>,
}

#[derive(Args)]
struct RecordArguments {
    /// The record, as `overlap-keys.tsv`
    record: PathBuf,
    /// Lists of the verbs `text` and `pictures`
    #[arg(required = true)]
    lists: Vec<PathBuf>,
}

#[derive(Args)]
struct ProfileArguments {
    /// Globs of shards, as `corpus/coco-captions/v4/train/*.parquet`
    #[arg(required = true)]
    shards: Vec<String>,
    /// Only these columns, by name; every column of texts or of lists of texts when left out
    #[arg(long, value_delimiter = ',')]
    columns: Option<Vec<String>>,
}

/// Runs `task` for every index below `count` in the pool, and gives the outputs in the order of
/// their indices.
fn map_indices<Output: Send>(
    pool: &mut fu::ThreadPool,
    count: usize,
    task: impl Fn(usize) -> Output + Sync,
) -> Result<Vec<Output>> {
    map_indices_with_scratch(pool, count, || (), |_, at| task(at))
}

/// The same, each worker with a scratch of its own from `scratch`.
fn map_indices_with_scratch<Scratch: Send, Output: Send>(
    pool: &mut fu::ThreadPool,
    count: usize,
    scratch: impl FnMut() -> Scratch,
    task: impl Fn(&mut Scratch, usize) -> Output + Sync,
) -> Result<Vec<Output>> {
    let workers = std::iter::repeat_with(scratch).map(|scratch| (scratch, Vec::new()));
    let mut workers: Vec<(Scratch, Vec<(usize, Output)>)> = workers.take(pool.threads_count()).collect();
    let indices = fu::ParallelRange::new(0..count);
    fu::fold_with_scratch(pool, indices, fu::DynamicScheduler, &mut workers, |(scratch, outputs), at, _, _| {
        outputs.push((at, task(scratch, at)));
    })?;
    let mut outputs: Vec<(usize, Output)> = workers.into_iter().flat_map(|(_, outputs)| outputs).collect();
    outputs.sort_unstable_by_key(|&(at, _)| at);
    Ok(outputs.into_iter().map(|(_, output)| output).collect())
}

/// Whether an error is a failure to read, as a mount gives while it replaces an object, rather than
/// a refusal of what was read, such as a null key or a missing column, which every attempt repeats.
fn is_read_failure(error: &anyhow::Error) -> bool {
    error.chain().any(|cause| {
        let arrow = cause.downcast_ref::<ArrowError>();
        cause.is::<std::io::Error>()
            || cause.is::<ParquetError>()
            || matches!(arrow, Some(ArrowError::ParquetError(_) | ArrowError::IoError(..)))
    })
}

/// Runs `read` until it works, as `shards::retry` does, but stops at the first refusal: only a
/// failure to read is tried again.
fn retry_read<T>(path: &Path, mut read: impl FnMut() -> Result<T>) -> Result<T> {
    let mut refusal = None;
    let outcome = parquet_and_tar_shards::retry(path, || match read() {
        Err(error) if !is_read_failure(&error) => {
            refusal = Some(error);
            Ok(None)
        }
        outcome => outcome.map(Some),
    })?;
    match outcome {
        Some(value) => Ok(value),
        None => Err(refusal.expect("only a refusal ends the attempts with nothing read")),
    }
}

/// Dataset, shard, key, fingerprint, role, test and share or distance; a list has the row and more
/// after them.
const RECORD_FIELDS: usize = 7;

/// The records of a list, each cut to the first fields as they are written; a quoted field may hold
/// a line break.
fn first_fields(list: &str) -> Vec<&str> {
    let (mut records, mut start, mut end, mut fields, mut is_quoted) = (Vec::new(), 0, None, 0, false);
    for (at, byte) in list.bytes().enumerate() {
        match byte {
            b'"' => is_quoted = !is_quoted,
            b'\t' if !is_quoted => {
                fields += 1;
                if fields == RECORD_FIELDS {
                    end = Some(at);
                }
            }
            b'\n' if !is_quoted => {
                records.push(&list[start..end.unwrap_or(at)]);
                (start, end, fields) = (at + 1, None, 0);
            }
            _ => {}
        }
    }
    records
}

fn read_file(path: &Path) -> Result<String> {
    fs::read_to_string(path).with_context(|| path.display().to_string())
}

/// The record of every row that held a test, which gains the rows of new lists at its end and never
/// changes a line.
struct Record {
    path: PathBuf,
    /// The first fields of every row it holds.
    known: HashSet<String>,
    /// How many rows it held when opened.
    before: usize,
    /// The bytes appended since.
    added: usize,
}

impl Record {
    fn open(path: &Path) -> Result<Self> {
        let record = read_file(path)?;
        ensure!(record.ends_with('\n'), "the record's last line has no end");
        let known: HashSet<String> = first_fields(&record).into_iter().map(str::to_string).collect();
        Ok(Self { path: path.to_path_buf(), before: known.len(), known, added: 0 })
    }

    /// Appends, in one write, the rows of the lists that it lacks, without the lists' headers.
    fn append<'list>(&mut self, lists: impl IntoIterator<Item = &'list str>) -> Result<()> {
        let mut added = String::new();
        for list in lists {
            for line in first_fields(list).into_iter().skip(1) {
                if self.known.insert(line.to_string()) {
                    added.extend([line, "\n"]);
                }
            }
        }
        OpenOptions::new().append(true).open(&self.path)?.write_all(added.as_bytes())?;
        self.added += added.len();
        Ok(())
    }

    fn print(&self) {
        println!("{} lines added to {}, {} bytes", self.known.len() - self.before, self.before, self.added);
    }
}

fn record_lists(arguments: &RecordArguments) -> Result<()> {
    let mut record = Record::open(&arguments.record)?;
    let lists = arguments.lists.iter().map(|list| read_file(list)).collect::<Result<Vec<_>>>()?;
    record.append(lists.iter().map(String::as_str))?;
    record.print();
    Ok(())
}

/// A text found in more rows than this is a stock phrase, or a template of a code generator.
const RARE_ROWS: usize = 30;
/// Copies when the text is rare.
const WITHHELD_WHEN_RARE: [&str; 3] = [PHRASE_IN_LONGER_TEXT, DOCSTRING, COPY_WITH_OTHER_NUMBERS];
const TEMPLATE: &str = "generated code shared by many rows";
/// Tests of captions: such a sentence beside another picture, film or sound is no copy of the
/// test's item.
const CAPTION_TESTS: [&str; 11] = [
    "whoops",
    "aro-relation",
    "aro-attribution",
    "sugarcrepe",
    "flickr30k",
    "msr-vtt",
    "didemo-moments",
    "clotho",
    "audiocaps",
    "xm3600",
    "coco-sm-google",
];
/// A row with one of these shows a picture, a film or a sound.
const MEDIA_COLUMNS: [&str; 3] = ["tar_byte_offset", "mp4", "audio"];
const REPEATED_CAPTION: &str = "caption beside other media";
const PHRASE_BESIDE_MEDIA: &str = "phrase beside other media";

const DEFAULT_TESTS: &str = "miracl-ar,miracl-bn,miracl-de,miracl-en,miracl-es,miracl-fa,miracl-fi,miracl-fr,\
miracl-hi,miracl-id,miracl-ja,miracl-ko,miracl-ru,miracl-sw,miracl-te,miracl-th,miracl-yo,miracl-zh,code-c,\
code-c_sharp,code-cpp,code-go,code-java,code-javascript,code-php,code-python,code-ruby,code-rust,tatoeba,wikimatrix,\
scifact,nfcorpus,flores-map,flores-th-lo,whoops,aro-relation,aro-attribution,sugarcrepe,flickr30k,msr-vtt,\
didemo-moments,clotho,audiocaps,xm3600,coco-sm-google,constructed-long-copies-en,constructed-long-copies-ru,\
constructed-long-copies-th";

/// A piece is this many letters.
const PIECE: usize = 30;
/// A test text gives a piece at every fifth letter, and its last one.
const STRIDE: usize = 5;
/// Under this many letters a test text is weak evidence inside a text of over twice its letters.
const SHORT_PHRASE: usize = 100;
const PHRASE_IN_LONGER_TEXT: &str = "short phrase in a longer text";
/// Kept apart from the phrases, as in a set of single sentences these are copies.
const COPY_OF_SHORT_TEXT: &str = "whole copy of a text under 30 letters";
const DOCSTRING: &str = "docstring of a test function";
const COPY_WITH_OTHER_NUMBERS: &str = "long run with other numbers";
/// Most are one template about another subject.
const OTHER_NUMBERS: &str = "other numbers";
/// So many letters and digits in a row, or half of a shorter text's, are copied.
const LONG_RUN: usize = 200;
/// Functions are compared by runs of this many words.
const WORDS: usize = 4;
const WHOLE: &str = "1.00";
const COPY: &str = "0.80";
const FILTER_BITS: u32 = 30;
const BUCKET_BITS: u32 = 24;

#[derive(Clone, Copy, PartialEq)]
enum RowKind {
    /// Found by its pieces, or whole when under 30 letters.
    Passage,
    /// An abstract, which training sets cut short and spell differently: half of its pieces and a
    /// long run are enough.
    Paper,
    /// As a passage, but many functions share one.
    Docstring,
    /// Found whole, by letters and numbers.
    Question,
}

struct TestText {
    /// As the lists name it: `miracl-th passage 17`.
    label: String,
    text: String,
    kind: RowKind,
    /// Longer training texts, in bytes, are not compared whole with this one.
    longest_whole: usize,
    /// What a docstring describes.
    function: Option<String>,
}

struct Entry {
    test: TestText,
    letters: usize,
    numbers: HashMap<String, usize>,
    pieces: usize,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct TextMatch {
    label: String,
    /// Of the test text's pieces, as the lists print it.
    share: String,
    /// Why this is no evidence of a copy, if it is not.
    weakness: Option<&'static str>,
}

/// The test texts by their pieces, and the rule by which a training text holds one of them.
struct Index<'table> {
    table: &'table FoldTable,
    entries: Vec<Entry>,
    /// Every piece of every test text in order, beside the entry it is from.
    pieces: Vec<(u64, u32)>,
    /// Where the pieces with each `BUCKET_BITS` top bits start.
    buckets: Vec<u32>,
    filter: Vec<u64>,
    whole: HashMap<Vec<u32>, Vec<u32>>,
    questions: HashMap<Vec<u32>, Vec<u32>>,
    /// The runs of four words in the function beside a docstring, by the docstring's label.
    functions: HashMap<String, HashSet<Vec<String>>>,
}

/// What a search reuses from text to text, and the matches it hands out.
#[derive(Default)]
struct SearchScratch {
    folded: Folded,
    /// The pieces of a text that the filter passes.
    found: Vec<u64>,
    /// The entries those pieces are from, once for each piece.
    owners: Vec<u32>,
    /// The entries the texts of a row hold, with their shares.
    held: Vec<(u32, String)>,
    /// The texts of a row with a space between, whose numbers count together.
    joined: String,
    matches: Vec<TextMatch>,
}

fn word_runs(code: &str) -> HashSet<Vec<String>> {
    let is_mark = |character: char| !character.is_alphanumeric() && character != '_';
    let words: Vec<_> = code.split(is_mark).filter(|word| !word.is_empty()).map(str::to_string).collect();
    words.windows(words.len().clamp(1, WORDS)).map(<[_]>::to_vec).collect()
}

/// The longest stretch that both hold.
fn longest_run(left: &[u32], right: &[u32]) -> usize {
    let (mut runs, mut longest) = (vec![0; left.len() + 1], 0);
    for letter in right {
        for at in (0..left.len()).rev() {
            runs[at + 1] = if left[at] == *letter { runs[at] + 1 } else { 0 };
            longest = longest.max(runs[at + 1]);
        }
    }
    longest
}

/// Calls `visit` with the hash of the 30 letters at every position.
#[inline]
fn for_each_piece(letters: &[u32], mut visit: impl FnMut(u64)) {
    const BASE: u64 = 0x9E37_79B9_7F4A_7C15;
    const MIX: u64 = 0xD6E8_FEB8_6659_FD93;
    const LEAVING: u64 = BASE.wrapping_pow(PIECE as u32);
    let mixed = |letter: u32| {
        let product = (letter as u64 + 1).wrapping_mul(MIX);
        product ^ (product >> 29)
    };
    let mut rolling = 0u64;
    for (at, &letter) in letters.iter().enumerate() {
        rolling = rolling.wrapping_mul(BASE).wrapping_add(mixed(letter));
        if at >= PIECE {
            rolling = rolling.wrapping_sub(mixed(letters[at - PIECE]).wrapping_mul(LEAVING));
        }
        if at + 1 >= PIECE {
            let product = rolling.wrapping_mul(MIX);
            visit(product ^ (product >> 31));
        }
    }
}

/// The filter's word and bit for a piece.
#[inline]
fn filter_place(piece: u64) -> (usize, u64) {
    let bit = piece >> (64 - FILTER_BITS);
    ((bit >> 6) as usize, 1 << (bit & 63))
}

impl<'table> Index<'table> {
    fn new(tests: Vec<TestText>, table: &'table FoldTable, pool: &mut fu::ThreadPool) -> Result<Self> {
        let folded = map_indices(pool, tests.len(), |at| Folded::of(&tests[at].text, table))?;
        let (mut whole, mut questions) = (HashMap::<_, Vec<u32>>::new(), HashMap::<_, Vec<u32>>::new());
        let mut pieces = Vec::new();
        let mut entries = Vec::with_capacity(tests.len());
        let functions = tests.iter().filter_map(|test| Some((test.label.clone(), word_runs(test.function.as_ref()?))));
        let functions = functions.collect();
        for (test, Folded { letters, letters_and_numbers }) in tests.into_iter().zip(folded) {
            let owner = u32::try_from(entries.len())?;
            let before = pieces.len();
            if test.kind == RowKind::Question {
                questions.entry(letters_and_numbers).or_default().push(owner);
            } else if letters.len() < PIECE {
                if letters.len() >= 8 {
                    whole.entry(letters).or_default().push(owner);
                }
            } else {
                let (mut at, last) = (0, letters.len() - PIECE);
                for_each_piece(&letters, |piece| {
                    if at % STRIDE == 0 || at == last {
                        pieces.push((piece, owner));
                    }
                    at += 1;
                });
            }
            entries.push(Entry {
                letters: count_letters(&test.text, table),
                numbers: numbers(&test.text),
                pieces: pieces.len() - before,
                test,
            });
        }
        pieces.sort_unstable();
        let mut buckets = vec![0u32; (1 << BUCKET_BITS) + 1];
        let mut filter = vec![0u64; 1 << (FILTER_BITS - 6)];
        for &(piece, _) in &pieces {
            buckets[(piece >> (64 - BUCKET_BITS)) as usize + 1] += 1;
            let (word, bit) = filter_place(piece);
            filter[word] |= bit;
        }
        for bucket in 1..buckets.len() {
            buckets[bucket] += buckets[bucket - 1];
        }
        Ok(Self { table, entries, pieces, buckets, filter, whole, questions, functions })
    }

    fn piece_count(&self) -> usize {
        self.pieces.len()
    }

    /// Appends the entries that `text` holds, with their shares, to `search.held`.
    fn held(&self, text: &str, is_key: bool, search: &mut SearchScratch) {
        if text.len() < 8 {
            return;
        }
        let SearchScratch { folded, found, owners, held, .. } = search;
        folded.refill(text, self.table);
        let fits = |&&owner: &&u32| text.len() <= self.entries[owner as usize].test.longest_whole;
        if let Some(questions) = self.questions.get(&folded.letters_and_numbers) {
            held.extend(questions.iter().filter(fits).map(|&owner| (owner, WHOLE.to_string())));
        }
        if is_key {
            return;
        }
        if folded.letters.len() < PIECE {
            if let Some(wholes) = self.whole.get(&folded.letters) {
                held.extend(wholes.iter().filter(fits).map(|&owner| (owner, WHOLE.to_string())));
            }
            return;
        }
        found.clear();
        for_each_piece(&folded.letters, |piece| {
            let (word, bit) = filter_place(piece);
            if self.filter[word] & bit != 0 {
                found.push(piece);
            }
        });
        found.sort_unstable();
        found.dedup();
        owners.clear();
        for &piece in found.iter() {
            let bucket = (piece >> (64 - BUCKET_BITS)) as usize;
            let candidates = &self.pieces[self.buckets[bucket] as usize..self.buckets[bucket + 1] as usize];
            owners.extend(candidates.iter().filter(|candidate| candidate.0 == piece).map(|candidate| candidate.1));
        }
        owners.sort_unstable();
        for same in owners.chunk_by(|left, right| left == right) {
            let Entry { pieces, test, .. } = &self.entries[same[0] as usize];
            // The lists compare the share as they print it, so 79.5% passes for 80%.
            let mut digits = [0; 4];
            write!(&mut digits[..], "{:.2}", same.len() as f64 / *pieces as f64).expect("a share is at most 1.00");
            let share = std::str::from_utf8(&digits).expect("a share is ASCII");
            if share >= if test.kind == RowKind::Paper { "0.50" } else { COPY } {
                held.push((same[0], share.to_string()));
            }
        }
    }

    /// The test texts that one column of one row holds, handed out of `search`; a list column has
    /// several texts, whose numbers count together.
    fn matches<'search>(
        &self,
        texts: &[impl AsRef<str>],
        is_key: bool,
        search: &'search mut SearchScratch,
    ) -> Drain<'search, TextMatch> {
        for text in texts {
            self.held(text.as_ref(), is_key, search);
        }
        if search.held.is_empty() {
            return search.matches.drain(..);
        }
        search.joined.clear();
        for (order, text) in texts.iter().enumerate() {
            search.joined.push_str(if order == 0 { "" } else { " " });
            search.joined.push_str(text.as_ref());
        }
        let present = numbers(&search.joined);
        let longest = texts.iter().map(|text| count_letters(text.as_ref(), self.table)).max().unwrap_or(0);
        let has_numbers = |entry: &Entry| {
            let shared: usize =
                entry.numbers.iter().map(|(number, &count)| count.min(*present.get(number).unwrap_or(&0))).sum();
            5 * shared >= 4 * entry.numbers.values().sum::<usize>()
        };
        let has_long_run = |entry: &Entry| {
            let test = Folded::of(&entry.test.text, self.table).letters_and_numbers;
            let folded = |text: &str| Folded::of(text, self.table).letters_and_numbers;
            let runs = texts.iter().map(|text| longest_run(&test, &folded(text.as_ref())));
            runs.max().unwrap_or(0) >= LONG_RUN.min(test.len().div_ceil(2))
        };
        // The first match wins; questions and papers lead, as other numbers do not clear them.
        let weakness = |entry: &Entry, share: &str| match (entry.test.kind, entry.letters) {
            (RowKind::Question, _) => None,
            (RowKind::Paper, _) if has_long_run(entry) => None,
            (RowKind::Paper, _) if share < COPY => Some(OTHER_NUMBERS),
            (_, letters) if !has_numbers(entry) => {
                let is_copy = letters >= SHORT_PHRASE && has_long_run(entry);
                Some(if is_copy { COPY_WITH_OTHER_NUMBERS } else { OTHER_NUMBERS })
            }
            (_, letters) if letters < PIECE => Some(COPY_OF_SHORT_TEXT),
            (RowKind::Docstring, _) => Some(DOCSTRING),
            (_, letters) if letters < SHORT_PHRASE && longest > 2 * letters => Some(PHRASE_IN_LONGER_TEXT),
            _ => None,
        };
        let SearchScratch { held, matches, .. } = search;
        for (owner, share) in held.drain(..) {
            let entry = &self.entries[owner as usize];
            let found = TextMatch { label: entry.test.label.clone(), weakness: weakness(entry, &share), share };
            // Entries can share a label, as the questions of one MIRACL language do.
            if !matches.contains(&found) {
                matches.push(found);
            }
        }
        matches.drain(..)
    }

    /// Whether the texts hold half of the function that the docstring with this label describes.
    fn holds_function(&self, label: &str, texts: &[&str]) -> bool {
        let Some(function) = self.functions.get(label) else { return false };
        let held: HashSet<_> = texts.iter().flat_map(|text| word_runs(text)).collect();
        2 * function.intersection(&held).count() >= function.len()
    }
}

fn parquet_files(folder: &Path) -> Result<Vec<PathBuf>> {
    let entries = fs::read_dir(folder).with_context(|| folder.display().to_string())?;
    let mut files = entries.map(|entry| Ok(entry?.path())).collect::<Result<Vec<_>>>()?;
    files.retain(|path| path.extension().is_some_and(|extension| extension == "parquet"));
    files.sort();
    ensure!(!files.is_empty(), "no Parquet files in {}", folder.display());
    Ok(files)
}

fn batches(path: &Path) -> Result<impl Iterator<Item = Result<RecordBatch>>> {
    let reader = ParquetRecordBatchReaderBuilder::try_new(File::open(path)?)?.build()?;
    Ok(reader.map(|batch| Ok(batch?)))
}

fn column<'a>(batch: &'a RecordBatch, name: &str) -> Result<&'a dyn Array> {
    Ok(batch.column_by_name(name).with_context(|| format!("no column {name}"))?.as_ref())
}

/// MIRACL's passages by their text with the title in front, as the frozen items have it.
fn untitled_passages(sources: &Path, language: &str) -> Result<HashMap<String, String>> {
    let mut bodies = HashMap::new();
    for path in parquet_files(&sources.join(format!("{language}-corpus")))? {
        for batch in batches(&path)? {
            let batch = batch?;
            let (titles, texts) =
                (column(&batch, "title")?.as_string::<i32>(), column(&batch, "text")?.as_string::<i32>());
            for (title, text) in titles.iter().zip(texts.iter()) {
                let (title, text) = (title.context("no title")?, text.context("no text")?);
                bodies.entry(format!("{title} {text}").trim().to_string()).or_insert_with(|| text.to_string());
            }
        }
    }
    Ok(bodies)
}

/// Every text of the test in `<folder>/test`, named by the folder: the Parquet files of its
/// queries, each beside a tar of its items.
///
/// A MIRACL passage is looked for without its title. MIRACL's questions are looked for whole, and
/// those of 30 letters or more also inside longer texts, which leaves out nearly all in Chinese,
/// Japanese, Korean and Telugu.
fn read_test_texts(folder: &Path, miracl_sources: &Path, table: &FoldTable) -> Result<Vec<TestText>> {
    let name = folder.file_name().and_then(|name| name.to_str()).context("the test has no name")?;
    let miracl_language = name.strip_prefix("miracl-");
    let bodies = miracl_language.map_or(Ok(HashMap::new()), |language| untitled_passages(miracl_sources, language))?;
    let item_kind = if matches!(name, "scifact" | "nfcorpus") { RowKind::Paper } else { RowKind::Passage };
    let longest_whole = if miracl_language.is_some() { 700 } else { 400 };
    let (mut tests, mut questions, mut item) = (Vec::new(), HashSet::new(), 0);
    for path in parquet_files(&folder.join("test"))? {
        let tar = File::open(path.with_extension("tar"))?;
        for batch in batches(&path)? {
            let batch = batch?;
            let modalities = column(&batch, "modality")?.as_string::<i32>();
            let offsets = column(&batch, "tar_byte_offset")?.as_primitive::<UInt64Type>();
            let lengths = column(&batch, "tar_byte_length")?.as_primitive::<UInt64Type>();
            for row in 0..batch.num_rows() {
                let mut function = None;
                let mut add = |label, text: &str, kind, function| {
                    let text =
                        text_columns_and_folding::decode_nested_html_entities(text).unwrap_or_else(|| text.to_string());
                    tests.push(TestText { label, text, kind, longest_whole, function });
                };
                if matches!(modalities.value(row), "text" | "code") {
                    let mut text = vec![0; usize::try_from(lengths.value(row))?];
                    tar.read_exact_at(&mut text, offsets.value(row))?;
                    let text = std::str::from_utf8(&text)?;
                    match miracl_language {
                        Some(_) => {
                            let body = bodies.get(text).map_or(text, String::as_str);
                            add(format!("{name} passage {item}"), body, RowKind::Passage, None);
                        }
                        None => add(format!("{name} item {item}"), text, item_kind, None),
                    }
                    function = name.starts_with("code-").then(|| text.to_string());
                }
                for (source, prefix) in [("texts", ""), ("negatives", "wrong ")] {
                    let queries = column(&batch, source)?.as_list::<i32>().value(row);
                    let queries = queries.as_struct();
                    let languages = queries.column_by_name("language").context("no language")?.as_string::<i32>();
                    let texts = queries.column_by_name("text").context("no text")?.as_string::<i32>();
                    for (place, (language, text)) in languages.iter().zip(texts.iter()).enumerate() {
                        let (language, text) = (language.context("no language")?, text.context("no text")?);
                        if miracl_language.is_some() {
                            if prefix.is_empty() && questions.insert(text.to_string()) {
                                add(format!("{name} question"), text, RowKind::Question, None);
                                if count_letters(text, table) >= PIECE {
                                    add(format!("{name} question {item}"), text, RowKind::Passage, None);
                                }
                            }
                        } else if function.is_some() {
                            let label = format!("{name} docstring {item} #{place}");
                            add(label, text, RowKind::Docstring, function.clone());
                        } else {
                            add(
                                format!("{name} {prefix}{language} query {item} #{place}"),
                                text,
                                RowKind::Passage,
                                None,
                            );
                        }
                    }
                }
                item += 1;
            }
        }
    }
    Ok(tests)
}

fn is_text(kind: &DataType) -> bool {
    match kind {
        DataType::Dictionary(_, value) => is_text(value),
        kind => kind.is_string(),
    }
}

fn is_text_column(field: &Field) -> bool {
    match field.data_type() {
        DataType::List(element) | DataType::LargeList(element) => is_text(element.data_type()),
        kind => is_text(kind),
    }
}

/// The type a dictionary of strings, alone or in a list, is cast to: the strings it holds.
fn undictionaried(kind: &DataType) -> Option<DataType> {
    let listed = |element: &FieldRef| {
        Some(Arc::new(element.as_ref().clone().with_data_type(undictionaried(element.data_type())?)))
    };
    match kind {
        DataType::Dictionary(_, value) => Some(value.as_ref().clone()),
        DataType::List(element) => Some(DataType::List(listed(element)?)),
        DataType::LargeList(element) => Some(DataType::LargeList(listed(element)?)),
        _ => None,
    }
}

/// What one worker reuses from row to row and from task to task.
#[derive(Default)]
struct ScanScratch {
    /// The texts of a row with their character references read.
    read: Vec<String>,
    search: SearchScratch,
}

struct RowMatch {
    row: usize,
    role: String,
    found: TextMatch,
}

/// A row group of a shard, the unit of parallel work.
struct Task {
    shard: usize,
    row_group: usize,
    first_row: usize,
}

fn scan(
    path: &Path,
    metadata: &ArrowReaderMetadata,
    task: &Task,
    index: &Index,
    scratch: &mut ScanScratch,
) -> Result<(usize, Vec<RowMatch>)> {
    let builder = ParquetRecordBatchReaderBuilder::new_with_metadata(File::open(path)?, metadata.clone());
    let fields = metadata.schema().fields();
    let mask = ProjectionMask::roots(
        builder.parquet_schema(),
        fields.iter().enumerate().filter(|(_, field)| is_text_column(field)).map(|(at, _)| at),
    );
    let reader = builder.with_projection(mask).with_row_groups(vec![task.row_group]).with_batch_size(4096).build()?;
    let (mut bytes, mut matches, mut first_row) = (0, Vec::new(), task.first_row);
    for batch in reader {
        let batch = batch?;
        let strings = batch.columns().iter().map(|column| match undictionaried(column.data_type()) {
            Some(kind) => Ok(cast(column, &kind)?),
            None => Ok(column.clone()),
        });
        let strings = strings.collect::<Result<Vec<ArrayRef>>>()?;
        let columns = strings.iter().map(TextRows::new).collect::<Result<Vec<_>>>()?;
        // The texts borrow this batch, so they cannot live in the worker's scratch.
        let (batch_matches, mut texts) = (matches.len(), Vec::new());
        for (field, column) in batch.schema().fields().iter().zip(&columns) {
            let role = field.name();
            for row in 0..batch.num_rows() {
                column.row(row, &mut texts);
                bytes += texts.iter().map(|text| text.len()).sum::<usize>();
                let found = if texts.iter().any(|text| sz::find(text, "&").is_some()) {
                    let read =
                        text_columns_and_folding::decode_all_nested_html_entities_into(&texts, &mut scratch.read);
                    index.matches(read, role == "key", &mut scratch.search)
                } else {
                    index.matches(&texts, role == "key", &mut scratch.search)
                };
                matches.extend(found.map(|found| RowMatch { row: first_row + row, role: role.clone(), found }));
            }
        }
        for RowMatch { row, found, .. } in &mut matches[batch_matches..] {
            let holds_function = |column| {
                TextRows::row(column, *row - first_row, &mut texts);
                index.holds_function(&found.label, &texts)
            };
            if found.weakness == Some(DOCSTRING) && columns.iter().any(holds_function) {
                found.weakness = None;
            }
        }
        first_row += batch.num_rows();
    }
    Ok((bytes, matches))
}

fn check_text_dataset(
    arguments: &TextArguments,
    dataset: &str,
    paths: &[PathBuf],
    index: &Index,
    pool: &mut fu::ThreadPool,
    record: Option<&mut Record>,
) -> Result<()> {
    let start = Instant::now();
    let metadata = map_indices(pool, paths.len(), |at| {
        let path = &paths[at];
        retry_read(path, || Ok(ArrowReaderMetadata::load(&File::open(path)?, Default::default())?))
    })?;
    let metadata = metadata.into_iter().collect::<Result<Vec<_>>>()?;
    let mut tasks = Vec::new();
    let mut row_count = 0;
    for (shard, footer) in metadata.iter().enumerate() {
        let mut first_row = 0;
        for (row_group, group) in footer.metadata().row_groups().iter().enumerate() {
            tasks.push(Task { shard, row_group, first_row });
            first_row += usize::try_from(group.num_rows())?;
        }
        row_count += first_row;
    }
    let scanned = map_indices_with_scratch(pool, tasks.len(), ScanScratch::default, |scratch, at| {
        let (task, path) = (&tasks[at], &paths[tasks[at].shard]);
        retry_read(path, || scan(path, &metadata[task.shard], task, index, scratch))
    })?;
    let scanned = scanned.into_iter().collect::<Result<Vec<_>>>()?;
    let bytes: usize = scanned.iter().map(|(bytes, _)| bytes).sum();

    let mut found = BTreeMap::<usize, Vec<RowMatch>>::new();
    for (task, (_, matches)) in tasks.iter().zip(scanned) {
        found.entry(task.shard).or_default().extend(matches);
    }
    found.retain(|_, matches| !matches.is_empty());
    let found: Vec<(usize, Vec<RowMatch>)> = found.into_iter().collect();
    let is_function = |label: &str| label.starts_with("code-") && label.contains(" item ");
    let mut functions = HashMap::<&str, HashSet<(usize, usize)>>::new();
    for (shard, matches) in &found {
        for RowMatch { row, found, .. } in matches.iter().filter(|each| is_function(&each.found.label)) {
            functions.entry(&found.label).or_default().insert((*shard, *row));
        }
    }
    let is_template = |label: &str| functions.get(label).is_some_and(|rows| rows.len() > RARE_ROWS);
    let is_caption = |label: &str| CAPTION_TESTS.contains(&label.split(' ').next().unwrap_or_default());

    let lists = map_indices(pool, found.len(), |at| -> Result<_> {
        let (shard, matches) = &found[at];
        let path = &paths[*shard];
        let has_media = metadata[*shard].schema().fields().iter().any(|field| MEDIA_COLUMNS.contains(&&**field.name()));
        let rows: Vec<usize> = matches.iter().map(|each| each.row).collect::<BTreeSet<_>>().into_iter().collect();
        let names = retry_read(path, || row_keys_and_fingerprints::fingerprint_rows(path, &rows))?;
        let weakness = |found: &TextMatch| match found.weakness {
            _ if is_template(&found.label) => Some(TEMPLATE),
            None if has_media && is_caption(&found.label) => Some(REPEATED_CAPTION),
            Some(weakness) if has_media && WITHHELD_WHEN_RARE.contains(&weakness) => Some(PHRASE_BESIDE_MEDIA),
            weakness => weakness,
        };
        let real: HashSet<usize> =
            matches.iter().filter(|each| weakness(&each.found).is_none()).map(|each| each.row).collect();
        let shard = path.strip_prefix(&arguments.root)?.to_str().context("the path is not UTF-8")?;
        let (mut real_lines, mut weak_lines, mut tests) = (BTreeSet::new(), BTreeSet::new(), BTreeSet::new());
        for RowMatch { row, role, found } in matches {
            let (name, at) = (&names[row], row.to_string());
            let mut fields = vec![dataset, shard, &name.key, &name.fingerprint, role, &found.label, &found.share, &at];
            let mut line = String::new();
            if real.contains(row) {
                row_keys_and_fingerprints::write_line(&fields, &mut line);
                real_lines.insert(line);
                if weakness(found).is_none() {
                    tests.insert(found.label.clone());
                }
            } else {
                fields.extend(weakness(found));
                row_keys_and_fingerprints::write_line(&fields, &mut line);
                weak_lines.insert(line);
            }
        }
        Ok((real.len(), rows.len() - real.len(), real_lines, weak_lines, tests))
    })?;
    let lists = lists.into_iter().collect::<Result<Vec<_>>>()?;
    let header = "dataset\tshard\tkey\trow_sha256\trole\ttest\tshare\trow";
    let (mut real, mut weak) = (format!("{header}\n"), format!("{header}\twhy\n"));
    let (mut real_rows, mut weak_rows, mut tests) = (0, 0, BTreeSet::new());
    for (real_count, weak_count, real_lines, weak_lines, labels) in lists {
        real_rows += real_count;
        weak_rows += weak_count;
        real.extend(real_lines);
        weak.extend(weak_lines);
        tests.extend(labels);
    }
    let mut totals = BTreeMap::<&str, usize>::new();
    for label in &tests {
        *totals.entry(label.split(' ').next().unwrap()).or_default() += 1;
    }
    let totals: Vec<String> = totals.iter().map(|(test, count)| format!("{test} {count}")).collect();
    fs::write(parquet_and_tar_shards::list_path(&arguments.output.join("weak"), dataset), &weak)?;
    // Before the list, whose file marks the dataset done, so a stopped run records it again.
    if let Some(record) = record {
        record.append([real.as_str()])?;
    }
    fs::write(parquet_and_tar_shards::list_path(&arguments.output, dataset), &real)?;
    println!(
        "{dataset}\t{}\t{row_count}\t{:.0}\t{real_rows}\t{weak_rows}\t{:.0}\t{}\t{}",
        paths.len(),
        bytes as f64 / 1e6,
        start.elapsed().as_secs_f64(),
        real.len() + weak.len(),
        totals.join(", ")
    );
    Ok(())
}

/// Lists the weak matches of rare texts, counted over every dataset with a list in `output`.
fn list_rare(output: &Path) -> Result<()> {
    let lists = |folder: PathBuf| -> Result<Vec<(OsString, String)>> {
        let mut lists = Vec::new();
        for entry in fs::read_dir(folder)? {
            let entry = entry?;
            if entry.path().is_file() {
                lists.push((entry.file_name(), fs::read_to_string(entry.path())?));
            }
        }
        Ok(lists)
    };
    let (real, weak) = (lists(output.to_path_buf())?, lists(output.join("weak"))?);
    let mut rows = HashMap::<&str, HashSet<(&str, &str)>>::new();
    for line in real.iter().chain(&weak).flat_map(|(_, list)| list.lines().skip(1)) {
        let fields: Vec<_> = line.split('\t').collect();
        let rows = rows.entry(fields[5]).or_default();
        if rows.len() <= RARE_ROWS {
            rows.insert((fields[1], fields[7]));
        }
    }
    fs::create_dir_all(output.join("rare"))?;
    for (name, list) in &weak {
        let is_rare = |line: &&str| {
            let fields: Vec<_> = line.split('\t').collect();
            WITHHELD_WHEN_RARE.contains(&fields[8]) && rows[fields[5]].len() <= RARE_ROWS
        };
        let lines: Vec<_> = list.lines().take(1).chain(list.lines().skip(1).filter(is_rare)).collect();
        fs::write(output.join("rare").join(name), lines.join("\n") + "\n")?;
    }
    Ok(())
}

fn check_texts(arguments: &TextArguments, table: &FoldTable, pool: &mut fu::ThreadPool) -> Result<()> {
    let mut record = arguments.record.as_deref().map(Record::open).transpose()?;
    let start = Instant::now();
    let datasets = parquet_and_tar_shards::unchecked_datasets(&arguments.root, &arguments.shards, &arguments.output)?;
    fs::create_dir_all(arguments.output.join("weak"))?;

    let tests = map_indices(pool, arguments.tests.len(), |at| {
        let test = &arguments.tests[at];
        read_test_texts(&arguments.evals.join(test), &arguments.miracl_sources, table).with_context(|| test.clone())
    })?;
    let tests: Vec<_> = tests.into_iter().collect::<Result<Vec<_>>>()?.into_iter().flatten().collect();
    let test_count = tests.len();
    let index = Index::new(tests, table, pool)?;
    println!("{test_count} test texts, {} pieces, {:.1} s", index.piece_count(), start.elapsed().as_secs_f64());
    println!("dataset\tshards\trows\ttext MB\tto cut\tweak\tseconds\tbytes written\ttest texts found");
    for (dataset, paths) in &datasets {
        let record = record.as_mut();
        check_text_dataset(arguments, dataset, paths, &index, pool, record).with_context(|| dataset.clone())?;
    }
    list_rare(&arguments.output)?;
    if let Some(record) = &record {
        record.print();
    }
    println!("peak memory {}", worker_pools_and_footprint::peak_memory()?);
    Ok(())
}

const COARSE: usize = 8;
const FINE: usize = 16;
/// Across and down.
const COARSE_BITS: usize = 2 * COARSE * COARSE;
const FINE_BITS: usize = 2 * FINE * FINE;
/// From each cell to the next across, then to the next down.
const STEPS: usize = 2 * FINE * (FINE - 1);
/// The corners and the cells of the largest grid cut: the fine one with a column or a row more.
const CORNERS: usize = (FINE + 2) * (FINE + 1);
const CELLS: usize = (FINE + 1) * FINE;
/// The shares of a side that a window leaves out.
const EDGES: [f64; 2] = [0.04, 0.08];
/// The whole frame, every choice of the four edges to leave out at both shares, and the square in
/// the middle.
const WINDOWS: usize = 32;
/// A picture is decoded at an eighth, a quarter or half of its size while its shorter side keeps
/// this many pixels.
const SHORTEST_SIDE: usize = 64;

/// Pairs further apart than this in the coarse hash's 128 bits are not compared by the fine one.
const COARSE_LIMIT: u32 = 36;
/// The same for copies that were only encoded again or resized.
const SAME_PICTURE_COARSE_LIMIT: u32 = 12;
/// Coarse hashes packed together, half a megabyte of them, so that they stay in a core's cache for
/// many pictures.
const BLOCK: usize = 32_768;
/// Coarse hashes of training pictures compared with a block at once, whose distances fill 32 MB.
const TILE: usize = 256;
/// Of altered copies of pictures, 99% of those that were only encoded again or resized are within
/// both limits.
const SAME_PICTURE_DISTANCE: u32 = 40;
const SAME_PICTURE_LIKENESS: f64 = 0.97;
/// Pictures read at once, some 50 MB of them.
const CHUNK: usize = 1024;
/// Pictures of a dataset that do not decode and are printed.
const UNREAD_SHOWN: usize = 5;

/// What of a picture is compared: whether each cell of a grid is brighter than the next one, for
/// the whole frame and for the frame without some of its edges.
///
/// Bit `cell` of the first half says whether the cell is brighter than the next across, and of the
/// second half than the next down, eight bits to a byte and the lowest first.
type Coarse = [nk::u1x8; COARSE_BITS / 8];

/// One window of a picture.
#[derive(Clone)]
struct Hash {
    fine: [nk::u1x8; FINE_BITS / 8],
    /// Of each cell's brightness.
    steps: Steps,
    /// Of each cell's brightness less the mean of its row and of its column: what is left of a
    /// picture that is more than an even sky over an even ground, or a frame around an even field.
    detail_steps: Steps,
}

/// The steps of brightness from cell to cell, and the sum of their squares.
#[derive(Clone)]
struct Steps {
    steps: [f32; STEPS],
    square: f64,
}

impl Steps {
    fn new(cells: &[f32; FINE * FINE]) -> Result<Self> {
        let across = (0..FINE * FINE).filter(|cell| cell % FINE + 1 < FINE).map(|cell| cells[cell + 1] - cells[cell]);
        let down = (0..FINE * (FINE - 1)).map(|cell| cells[cell + FINE] - cells[cell]);
        let mut steps = [0.0; STEPS];
        for (step, value) in steps.iter_mut().zip(across.chain(down)) {
            *step = value;
        }
        Ok(Self { square: <f32 as nk::Dot>::dot(&steps, &steps)?, steps })
    }

    fn likeness(&self, other: &Self) -> Result<f64> {
        // At least 1, so a flat window is like nothing and faint ones count for less.
        let norms = (self.square * other.square).sqrt().max(1.0);
        Ok(<f32 as nk::Dot>::dot(&self.steps, &other.steps)? / norms)
    }
}

/// A decoded picture, whose sums lie in the scratch that it was decoded with.
struct Picture {
    /// Every window's, the whole frame first.
    coarse: [Coarse; WINDOWS],
    width: usize,
    height: usize,
    start: usize,
}

/// What a worker reuses from picture to picture: the brightness of the last one decoded, and the
/// sums of each one decoded since `sums` was cleared, end to end.
#[derive(Default)]
struct PictureScratch {
    pixels: Vec<u8>,
    sums: Vec<u32>,
}

/// Sums of the brightness above and left of every pixel corner.
struct Sums<'scratch> {
    width: usize,
    height: usize,
    sums: &'scratch [u32],
}

impl Sums<'_> {
    /// The sum above and left of a point between pixel corners.
    fn at(&self, x: f64, y: f64) -> f64 {
        let (column, row) = ((x as usize).min(self.width - 1), (y as usize).min(self.height - 1));
        let (right, down) = (x - column as f64, y - row as f64);
        let corner = |row: usize, column: usize| self.sums[row * (self.width + 1) + column] as f64;
        (corner(row, column) * (1.0 - right) + corner(row, column + 1) * right) * (1.0 - down)
            + (corner(row + 1, column) * (1.0 - right) + corner(row + 1, column + 1) * right) * down
    }

    /// The left, top, right and bottom that a window leaves out.
    fn edges(&self, window: usize) -> [f64; 4] {
        let sides = [self.width as f64, self.height as f64];
        if window == WINDOWS - 1 {
            return std::array::from_fn(|edge| (sides[edge % 2] - sides[0].min(sides[1])) / 2.0);
        }
        let (share, chosen) = if window < 16 { (EDGES[0], window) } else { (EDGES[1], window - 15) };
        std::array::from_fn(|edge| if chosen >> edge & 1 == 1 { share * sides[edge % 2] } else { 0.0 })
    }

    /// The mean brightness of every cell of a window cut into a grid, row by row.
    fn cells(&self, window: usize, columns: usize, rows: usize) -> [f64; CELLS] {
        let (width, height) = (self.width as f64, self.height as f64);
        let [left, top, right, bottom] = self.edges(window);
        let cell_width = (width - left - right) / columns as f64;
        let cell_height = (height - top - bottom) / rows as f64;
        let mut corners = [0.0; CORNERS];
        for (at, corner) in corners[..(rows + 1) * (columns + 1)].iter_mut().enumerate() {
            let (row, column) = (at / (columns + 1), at % (columns + 1));
            *corner = self.at(left + column as f64 * cell_width, top + row as f64 * cell_height);
        }
        let corner = |row: usize, column: usize| corners[row * (columns + 1) + column];
        let mut cells = [0.0; CELLS];
        for (cell, mean) in cells[..rows * columns].iter_mut().enumerate() {
            let (row, column) = (cell / columns, cell % columns);
            let sum =
                corner(row + 1, column + 1) - corner(row, column + 1) - corner(row + 1, column) + corner(row, column);
            *mean = sum / (cell_width * cell_height);
        }
        cells
    }

    /// Whether each cell is brighter than the next, across and then down.
    fn differences<const BYTES: usize>(&self, window: usize, side: usize) -> [nk::u1x8; BYTES] {
        let (across, down) = (self.cells(window, side + 1, side), self.cells(window, side, side + 1));
        let mut bits = [nk::u1x8(0); BYTES];
        for cell in 0..side * side {
            let (row, column) = (cell / side, cell % side);
            let here = row * (side + 1) + column;
            bits[cell / 8].0 |= ((across[here] > across[here + 1]) as u8) << (cell % 8);
            bits[BYTES / 2 + cell / 8].0 |= ((down[cell] > down[cell + side]) as u8) << (cell % 8);
        }
        bits
    }
}

impl Picture {
    /// Appends the sums of a picture's brightness to `sums`.
    fn new(pixels: &[u8], width: usize, height: usize, sums: &mut Vec<u32>) -> Self {
        let start = sums.len();
        sums.resize(start + (width + 1) * (height + 1), 0);
        let own = &mut sums[start..];
        for row in 0..height {
            let mut line = 0;
            for column in 0..width {
                line += u32::from(pixels[row * width + column]);
                own[(row + 1) * (width + 1) + column + 1] = own[row * (width + 1) + column + 1] + line;
            }
        }
        let view = Sums { width, height, sums: own };
        Self { coarse: std::array::from_fn(|window| view.differences(window, COARSE)), width, height, start }
    }

    fn sums<'scratch>(&self, sums: &'scratch [u32]) -> Sums<'scratch> {
        Sums {
            width: self.width,
            height: self.height,
            sums: &sums[self.start..][..(self.width + 1) * (self.height + 1)],
        }
    }

    /// The hash of a window, from the sums the picture was decoded into.
    fn hash(&self, window: usize, sums: &[u32]) -> Result<Hash> {
        let sums = self.sums(sums);
        let cells = sums.cells(window, FINE, FINE);
        let mean = |places: &mut dyn Iterator<Item = usize>| places.map(|at| cells[at]).sum::<f64>() / FINE as f64;
        let rows: [f64; FINE] = std::array::from_fn(|row| mean(&mut (row * FINE..(row + 1) * FINE)));
        let columns: [f64; FINE] = std::array::from_fn(|column| mean(&mut (column..FINE * FINE).step_by(FINE)));
        let brightness = std::array::from_fn(|cell| cells[cell] as f32);
        let details = std::array::from_fn(|cell| (cells[cell] - rows[cell / FINE] - columns[cell % FINE]) as f32);
        Ok(Hash {
            fine: sums.differences(window, FINE),
            steps: Steps::new(&brightness)?,
            detail_steps: Steps::new(&details)?,
        })
    }
}

/// How far apart two windows are.
#[derive(Clone, Copy)]
struct Difference {
    /// Of the fine hash's 512 bits, how many differ.
    distance: u32,
    /// The cosine between the steps of brightness from cell to cell. Unlike the bits it weighs an
    /// edge over the slope of a sky, which any two pictures of a sky share.
    likeness: f64,
    /// The same of the details alone.
    detail_likeness: f64,
}

impl Difference {
    fn new(left: &Hash, right: &Hash) -> Result<Self> {
        Ok(Self {
            distance: <nk::u1x8 as nk::Hamming>::hamming(&left.fine, &right.fine)?,
            likeness: left.steps.likeness(&right.steps)?,
            detail_likeness: left.detail_steps.likeness(&right.detail_steps)?,
        })
    }

    fn is_same(&self) -> bool {
        self.distance <= 120 && self.likeness >= 0.8 && self.detail_likeness >= 0.7
    }

    /// Of these most are other pictures, but copies cut further are among them.
    fn is_borderline(&self) -> bool {
        self.distance <= 130 && self.likeness >= 0.6
    }
}

/// Decodes the brightness alone, at the smallest scale that is still fine enough, and appends its
/// sums to the scratch's.
fn decode(jpeg: &[u8], decompressor: &mut Decompressor, scratch: &mut PictureScratch) -> Result<Picture> {
    let header = match decompressor.read_header(jpeg) {
        Ok(header) => header,
        // TurboJPEG keeps the failed marker in the handle and fails every later header with it.
        Err(error) => {
            *decompressor = Decompressor::new()?;
            return Err(error.into());
        }
    };
    let shorter = header.width.min(header.height);
    let factor = [ScalingFactor::ONE_EIGHTH, ScalingFactor::ONE_QUARTER, ScalingFactor::ONE_HALF]
        .into_iter()
        .find(|factor| factor.scale(shorter) >= SHORTEST_SIDE)
        .unwrap_or(ScalingFactor::ONE);
    decompressor.set_scaling_factor(factor)?;
    let (width, height) = (factor.scale(header.width), factor.scale(header.height));
    ensure!(width > 0 && height > 0, "an empty picture");
    let PictureScratch { pixels, sums } = scratch;
    pixels.resize(width * height, 0);
    let image = Image { pixels: pixels.as_mut_slice(), width, pitch: width, height, format: PixelFormat::GRAY };
    decompressor.decompress(jpeg, image)?;
    Ok(Picture::new(pixels, width, height, sums))
}

/// Where the pictures of a shard lie in its tar.
struct Shard {
    path: PathBuf,
    ranges: Vec<(u64, usize)>,
}

impl Shard {
    fn open(path: PathBuf) -> Result<Self> {
        let builder = ParquetRecordBatchReaderBuilder::try_new(File::open(&path)?)?;
        let names = ["tar_byte_offset", "tar_byte_length"];
        let mask = ProjectionMask::columns(builder.parquet_schema(), names);
        let mut ranges = Vec::new();
        for batch in builder.with_projection(mask).build()? {
            let batch = batch?;
            let [offsets, lengths] = names.map(|name| {
                let column = batch.column_by_name(name).with_context(|| format!("no column {name}"))?;
                ensure!(column.null_count() == 0, "{name} has nulls");
                Ok(cast(column, &DataType::UInt64)?.as_primitive::<UInt64Type>().clone())
            });
            let (offsets, lengths) = (offsets?, lengths?);
            for (&at, &length) in offsets.values().iter().zip(lengths.values()) {
                ranges.push((at, usize::try_from(length)?));
            }
        }
        Ok(Self { path, ranges })
    }

    fn open_tar(&self) -> Result<File> {
        Ok(File::open(self.path.with_extension("tar"))?)
    }

    fn read(&self, row: usize) -> Result<Vec<u8>> {
        let (offset, length) = self.ranges[row];
        let mut jpeg = vec![0; length];
        self.open_tar()?.read_exact_at(&mut jpeg, offset)?;
        Ok(jpeg)
    }

    /// Visits the pictures of some rows, read together unless other bytes between them are more
    /// than they are.
    fn visit(
        &self,
        rows: Range<usize>,
        bytes: &mut Vec<u8>,
        visit: &mut impl FnMut(usize, &[u8]) -> Result<()>,
    ) -> Result<()> {
        let ranges = &self.ranges[rows.clone()];
        let start = ranges.iter().map(|&(offset, _)| offset).min().context("no rows")?;
        let end = ranges.iter().map(|&(offset, length)| offset + length as u64).max().context("no rows")?;
        let wanted: usize = ranges.iter().map(|&(_, length)| length).sum();
        let spanned = usize::try_from(end - start)?;
        if rows.len() > 1 && spanned > 2 * (wanted + 1024 * rows.len()) {
            let middle = rows.start + rows.len() / 2;
            self.visit(rows.start..middle, bytes, visit)?;
            return self.visit(middle..rows.end, bytes, visit);
        }
        bytes.resize(spanned, 0);
        retry_read(&self.path, || Ok(self.open_tar()?.read_exact_at(bytes, start)?))?;
        for (row, &(offset, length)) in rows.zip(ranges) {
            let at = usize::try_from(offset - start)?;
            visit(row, &bytes[at..at + length])?;
        }
        Ok(())
    }
}

fn open_shards(paths: &[PathBuf], pool: &mut fu::ThreadPool) -> Result<Vec<Shard>> {
    let opened = map_indices(pool, paths.len(), |at| retry_read(&paths[at], || Shard::open(paths[at].clone())));
    opened?.into_iter().collect()
}

/// The pictures looked for.
struct Tests {
    labels: Vec<String>,
    keys: Keys,
    /// How many windows of a picture are compared, and how near the coarse hashes of two must be.
    windows: usize,
    limit: u32,
    /// The whole frames, and apart from them every window of every picture, packed in blocks.
    whole: Vec<Packed>,
    coarse: Vec<Packed>,
    hashes: Vec<Hash>,
}

type Packed = nk::DotsPackedMatrix<nk::u1x8>;

/// A picture looked for: its label, its key, and the hashes of its windows, the whole frame first.
type TestPicture = (String, (KeyForm, Vec<u8>), Vec<(Coarse, Hash)>);

fn test_picture(
    label: String,
    key: (KeyForm, Vec<u8>),
    picture: &Picture,
    sums: &[u32],
    windows: usize,
) -> Result<TestPicture> {
    let hashes = (0..windows).map(|window| Ok((picture.coarse[window], picture.hash(window, sums)?)));
    Ok((label, key, hashes.collect::<Result<_>>()?))
}

/// What `Tests::near` reuses from chunk to chunk.
#[derive(Default)]
struct NearScratch {
    queries: Vec<Coarse>,
    distances: Vec<u32>,
    /// The picture, the test, the picture's window and the test's.
    pairs: Vec<(usize, usize, usize, usize)>,
}

impl Tests {
    fn new(pictures: Vec<TestPicture>, windows: usize, limit: u32) -> Result<Self> {
        let count = pictures.len();
        let (mut labels, mut keys) = (Vec::with_capacity(count), Keys::default());
        let (mut whole, mut coarse) = (Vec::with_capacity(count), Vec::with_capacity(count * windows));
        let mut hashes = Vec::with_capacity(count * windows);
        for (label, (form, key), windows) in pictures {
            labels.push(label);
            keys.push(form, &key);
            whole.push(windows[0].0);
            for (window, hash) in windows {
                coarse.push(window);
                hashes.push(hash);
            }
        }
        Ok(Self { labels, keys, windows, limit, whole: pack(&mut whole)?, coarse: pack(&mut coarse)?, hashes })
    }

    /// The tests near each training picture: its whole frame beside every window of theirs, and the
    /// other way around.
    fn near(
        &self,
        pictures: &[(usize, Picture)],
        sums: &[u32],
        scratch: &mut NearScratch,
    ) -> Result<Vec<(usize, PictureMatch)>> {
        let NearScratch { queries, distances, pairs } = scratch;
        let (windows, others) = (self.windows, self.windows - 1);
        pairs.clear();
        queries.clear();
        queries.extend(pictures.iter().map(|(_, picture)| picture.coarse[0]));
        collect_near(queries, &self.coarse, self.limit, distances, |at, place| {
            pairs.push((at, place / windows, 0, place % windows))
        })?;
        queries.clear();
        queries.extend(pictures.iter().flat_map(|(_, picture)| picture.coarse[1..windows].iter().copied()));
        collect_near(queries, &self.whole, self.limit, distances, |at, test| {
            pairs.push((at / others, test, 1 + at % others, 0))
        })?;
        pairs.sort_unstable();
        let mut matches = Vec::new();
        for pairs in pairs.chunk_by(|left, right| left.0 == right.0) {
            let (row, picture) = &pictures[pairs[0].0];
            let mut hashes = [const { None }; WINDOWS];
            for pairs in pairs.chunk_by(|left, right| left.1 == right.1) {
                let mut best = None;
                for &(_, test, ours, theirs) in pairs {
                    let hash = match &mut hashes[ours] {
                        Some(hash) => hash,
                        empty => empty.insert(picture.hash(ours, sums)?),
                    };
                    let difference = Difference::new(hash, &self.hashes[test * windows + theirs])?;
                    let rank = |difference: &Difference| (!difference.is_same(), difference.distance);
                    let is_match = match windows {
                        1 => is_same_picture(&difference),
                        _ => difference.is_same() || difference.is_borderline(),
                    };
                    if is_match && best.is_none_or(|known| rank(&difference) < rank(&known)) {
                        best = Some(difference);
                    }
                }
                matches.extend(best.map(|difference| (*row, PictureMatch { test: pairs[0].1, difference })));
            }
        }
        Ok(matches)
    }
}

/// Whether one was only encoded again or resized to make the other.
fn is_same_picture(difference: &Difference) -> bool {
    difference.distance <= SAME_PICTURE_DISTANCE && difference.likeness >= SAME_PICTURE_LIKENESS
}

/// Packs hashes in blocks.
fn pack(hashes: &mut [Coarse]) -> Result<Vec<Packed>> {
    let block = |hashes: &mut [Coarse]| -> Result<Packed> {
        let shape = [hashes.len(), COARSE_BITS];
        Ok(nk::DotsPackedMatrix::new(&nk::MatrixSpan::from_slice(hashes.as_flattened_mut(), &shape)?)?)
    };
    hashes.chunks_mut(BLOCK).map(block).collect()
}

/// Calls `near` with the place of each query and of each packed hash within `limit` of it.
fn collect_near(
    queries: &mut [Coarse],
    blocks: &[Packed],
    limit: u32,
    distances: &mut Vec<u32>,
    mut near: impl FnMut(usize, usize),
) -> Result<()> {
    for (tile, queries) in queries.chunks_mut(TILE).enumerate() {
        let rows = queries.len();
        let queries = nk::MatrixSpan::from_slice(queries.as_flattened_mut(), &[rows, COARSE_BITS])?;
        for (block, packed) in blocks.iter().enumerate() {
            let columns = packed.shape()?.columns;
            distances.resize(rows * columns, 0);
            let mut output = nk::MatrixSpan::from_slice(distances, &[rows, columns])?;
            nk::HammingsPackedOps::hammings_packed_into(&queries, packed, &mut output)?;
            for (row, distances) in distances.chunks_exact(columns).enumerate() {
                for (column, _) in distances.iter().enumerate().filter(|&(_, &distance)| distance <= limit) {
                    near(tile * TILE + row, block * BLOCK + column);
                }
            }
        }
    }
    Ok(())
}

struct PictureMatch {
    test: usize,
    difference: Difference,
}

fn read_test_pictures(folders: &[PathBuf], pool: &mut fu::ThreadPool) -> Result<Vec<TestPicture>> {
    let mut pictures = Vec::new();
    for folder in folders {
        let name = folder.file_name().and_then(|name| name.to_str()).context("the test has no name")?;
        let shards = parquet_and_tar_shards::find_shards(folder, &["test/*.parquet".to_string()])?;
        let mut first_item = 0;
        for shard in shards.into_iter().map(Shard::open) {
            let shard = shard?;
            let count = shard.ranges.len();
            let keys = Keys::read(&shard.path)?;
            let state = || (Decompressor::new(), PictureScratch::default());
            let decoded = map_indices_with_scratch(pool, count, state, |(decompressor, scratch), row| {
                let decompressor = decompressor.as_mut().map_err(|error| anyhow::anyhow!("{error}"))?;
                scratch.sums.clear();
                let picture = decode(&shard.read(row)?, decompressor, scratch)?;
                let label = format!("{name} item {}", first_item + row);
                test_picture(label, keys.get(row).owned(), &picture, &scratch.sums, WINDOWS)
            })?;
            let before = pictures.len();
            let mut failures = decoded.into_iter().filter_map(|one| one.map(|picture| pictures.push(picture)).err());
            let failure = failures.next();
            let failed = failures.count() + failure.is_some() as usize;
            if let Some(failure) = failure {
                println!("{name}: {failed} items of {count} not read, the first: {failure:#}");
            }
            ensure!(pictures.len() > before, "{name} has no pictures");
            first_item += count;
        }
    }
    Ok(pictures)
}

/// Every picture of the test shards once, by its key, which is a hash of the file.
fn read_own_tests(shards: &[Shard], root: &Path, pool: &mut fu::ThreadPool) -> Result<Vec<TestPicture>> {
    let mut seen = HashSet::new();
    let mut chosen = Vec::new();
    for shard in shards {
        let place = shard.path.strip_prefix(root)?.with_extension("").display().to_string();
        let keys = retry_read(&shard.path, || Keys::read(&shard.path))?;
        let keys =
            keys.iter().enumerate().filter(|(_, key)| seen.insert(key.owned())).map(|(row, key)| (row, key.owned()));
        let keys: Vec<(usize, (KeyForm, Vec<u8>))> = keys.collect();
        chosen.extend(keys.chunks(CHUNK).map(|keys| (shard, place.clone(), keys.to_vec())));
    }
    let state = || (Decompressor::new().expect("no JPEG decoder"), Vec::new(), PictureScratch::default());
    let read = map_indices_with_scratch(pool, chosen.len(), state, |worker, at| -> Result<(Vec<_>, Unread)> {
        let ((decompressor, jpegs, scratch), (shard, place, keys)) = (worker, &chosen[at]);
        let (mut pictures, mut unread) = (Vec::with_capacity(keys.len()), Unread::default());
        let by_row: HashMap<usize, &(KeyForm, Vec<u8>)> = keys.iter().map(|(row, key)| (*row, key)).collect();
        let (first, last) = (*by_row.keys().min().context("no rows")?, *by_row.keys().max().context("no rows")?);
        shard.visit(first..last + 1, jpegs, &mut |row, jpeg| {
            scratch.sums.clear();
            let Some(key) = by_row.get(&row) else { return Ok(()) };
            match decode(jpeg, decompressor, scratch) {
                Ok(picture) => {
                    let label = format!("{place} row {row}");
                    pictures.push(test_picture(label, (*key).clone(), &picture, &scratch.sums, 1)?);
                }
                Err(error) => unread.add(row, &shard.path, &error),
            }
            Ok(())
        })?;
        Ok((pictures, unread))
    })?;
    let (mut pictures, mut unread) = (Vec::new(), Unread::default());
    for read in read {
        let (read, chunk_unread) = read?;
        pictures.extend(read);
        unread.follow(chunk_unread);
    }
    let (count, distinct, unread) = (pictures.len(), seen.len(), unread.count);
    println!("{count} of {distinct} distinct pictures read from {} test shards, {unread} not read", shards.len());
    Ok(pictures)
}

/// A name, the longer side after resizing or zero to keep it, the share cut from each edge (left,
/// top, right, bottom), and the quality of the new encoding. A negative cut adds a black border,
/// and NaN keeps the square in the middle.
type Alteration = (&'static str, usize, [f64; 4], i32);

const ALTERATIONS: [Alteration; 12] = [
    ("quality-50", 0, [0.0; 4], 50),
    ("quality-20", 0, [0.0; 4], 20),
    ("side-512", 512, [0.0; 4], 85),
    ("side-256", 256, [0.0; 4], 75),
    ("side-128", 128, [0.0; 4], 75),
    ("crop-2%-each-side", 512, [0.02; 4], 80),
    ("crop-5%-each-side", 512, [0.05; 4], 80),
    ("crop-10%-each-side", 512, [0.1; 4], 80),
    ("crop-10%-one-side", 512, [0.1, 0.0, 0.0, 0.0], 80),
    ("crop-15%-each-side", 512, [0.15; 4], 80),
    ("square", 256, [f64::NAN; 4], 80),
    ("border-5%", 512, [-0.05; 4], 80),
];

fn alter(jpeg: &[u8], (_, side, cuts, quality): Alteration) -> Result<Vec<u8>> {
    let source = turbojpeg::decompress(jpeg, PixelFormat::RGB)?;
    let (width, height) = (source.width as f64, source.height as f64);
    let cuts = if cuts[0].is_nan() {
        [width, height, width, height].map(|side| (1.0 - width.min(height) / side) / 2.0)
    } else {
        cuts
    };
    let (left, top) = (cuts[0] * width, cuts[1] * height);
    let (kept_width, kept_height) = (width * (1.0 - cuts[0] - cuts[2]), height * (1.0 - cuts[1] - cuts[3]));
    let scale = if side == 0 { 1.0 } else { (side as f64 / kept_width.max(kept_height)).min(1.0) };
    let (new_width, new_height) =
        (((kept_width * scale).round() as usize).max(1), ((kept_height * scale).round() as usize).max(1));
    let mut pixels = vec![0u8; new_width * new_height * 3];
    for (at, pixel) in pixels.chunks_mut(3).enumerate() {
        // The mean of the source pixels under the new one.
        let span = |at: usize, start: f64, step: f64, end: usize| {
            let first = (start + at as f64 * step).round();
            let last = (start + (at + 1) as f64 * step).round().max(first + 1.0);
            first.max(0.0) as usize..(last.max(0.0) as usize).min(end)
        };
        let columns = span(at % new_width, left, kept_width / new_width as f64, source.width);
        let rows = span(at / new_width, top, kept_height / new_height as f64, source.height);
        let count = (columns.len() * rows.len()).max(1);
        for (channel, value) in pixel.iter_mut().enumerate() {
            let places = rows.clone().flat_map(|row| columns.clone().map(move |column| (row, column)));
            let sum: usize =
                places.map(|(row, column)| usize::from(source.pixels[row * source.pitch + column * 3 + channel])).sum();
            *value = u8::try_from(sum / count)?;
        }
    }
    let mut compressor = Compressor::new()?;
    compressor.set_quality(quality)?;
    compressor.set_subsamp(Subsamp::Sub2x2)?;
    let image = Image {
        pixels: pixels.as_slice(),
        width: new_width,
        pitch: new_width * 3,
        height: new_height,
        format: PixelFormat::RGB,
    };
    Ok(compressor.compress_to_vec(image)?)
}

/// Every alteration of `count` pictures spread over the shards, labelled by the alteration and the
/// picture's place, to see which of them the check finds again.
fn altered_copies(shards: &[Shard], count: usize, pool: &mut fu::ThreadPool) -> Result<Vec<TestPicture>> {
    let places: Vec<(usize, usize)> =
        (0..shards.len()).flat_map(|shard| (0..shards[shard].ranges.len()).map(move |row| (shard, row))).collect();
    let chosen: Vec<(usize, usize)> = places.iter().step_by(places.len().div_ceil(count)).copied().collect();
    let copies = map_indices(pool, chosen.len(), |at| {
        let (shard, row) = chosen[at];
        let jpeg = shards[shard].read(row)?;
        let place = format!("{} row {row}", shards[shard].path.file_stem().unwrap().display());
        let mut scratch = PictureScratch::default();
        ALTERATIONS
            .into_iter()
            .map(|alteration| {
                scratch.sums.clear();
                let picture = decode(&alter(&jpeg, alteration)?, &mut Decompressor::new()?, &mut scratch)?;
                let key = (KeyForm::Text, place.as_bytes().to_vec());
                test_picture(format!("{} item", alteration.0), key, &picture, &scratch.sums, WINDOWS)
            })
            .collect::<Result<Vec<_>>>()
    })?;
    Ok(copies.into_iter().collect::<Result<Vec<_>>>()?.into_iter().flatten().collect())
}

/// The pictures of a chunk that did not decode: how many, and the first few as they are printed.
#[derive(Default)]
struct Unread {
    count: usize,
    lines: Vec<String>,
}

impl Unread {
    fn add(&mut self, row: usize, path: &Path, error: &anyhow::Error) {
        if self.count < UNREAD_SHOWN {
            self.lines.push(format!("not read: row {row} of {}: {error:#}", path.display()));
        }
        self.count += 1;
    }

    /// Counts a later chunk's, and prints its lines while fewer than `UNREAD_SHOWN` are printed.
    fn follow(&mut self, later: Unread) {
        for line in later.lines.iter().take(UNREAD_SHOWN.saturating_sub(self.count)) {
            println!("{line}");
        }
        self.count += later.count;
    }
}

/// What a worker found in one chunk of a shard's pictures.
#[derive(Default)]
struct ChunkScan {
    bytes: usize,
    unread: Unread,
    found: Vec<(usize, usize, PictureMatch)>,
}

fn check_picture_dataset(
    arguments: &PictureArguments,
    dataset: &str,
    shards: &[Shard],
    tests: &Tests,
    pool: &mut fu::ThreadPool,
    mut record: Option<&mut Record>,
) -> Result<()> {
    let (root, output) = (&arguments.root, &arguments.output);
    let start = Instant::now();
    let chunks: Vec<(usize, usize)> = (0..shards.len())
        .flat_map(|shard| (0..shards[shard].ranges.len()).step_by(CHUNK).map(move |first| (shard, first)))
        .collect();
    let state = || {
        let decompressor = Decompressor::new().expect("no JPEG decoder");
        (decompressor, Vec::new(), PictureScratch::default(), Vec::new(), NearScratch::default())
    };
    let scanned = map_indices_with_scratch(pool, chunks.len(), state, |worker, at| -> Result<ChunkScan> {
        let ((decompressor, jpegs, scratch, pictures, near), (place, first)) = (worker, chunks[at]);
        let shard = &shards[place];
        let mut scanned = ChunkScan::default();
        pictures.clear();
        scratch.sums.clear();
        shard.visit(first..(first + CHUNK).min(shard.ranges.len()), jpegs, &mut |row, jpeg| {
            scanned.bytes += jpeg.len();
            match decode(jpeg, decompressor, scratch) {
                Ok(picture) => pictures.push((row, picture)),
                Err(error) => scanned.unread.add(row, &shard.path, &error),
            }
            Ok(())
        })?;
        let found = tests.near(pictures, &scratch.sums, near)?;
        scanned.found = found.into_iter().map(|(row, each)| (place, row, each)).collect();
        Ok(scanned)
    })?;
    let (mut found, mut bytes, mut unread) = (Vec::new(), 0, Unread::default());
    for scanned in scanned {
        let scanned = scanned?;
        bytes += scanned.bytes;
        unread.follow(scanned.unread);
        found.extend(scanned.found);
    }
    let unread = unread.count;
    let seconds = start.elapsed().as_secs_f64();
    let count: usize = shards.iter().map(|shard| shard.ranges.len()).sum();

    let groups: Vec<&[(usize, usize, PictureMatch)]> = found.chunk_by(|left, right| left.0 == right.0).collect();
    let lists = map_indices(pool, groups.len(), |at| -> Result<Vec<_>> {
        let matches = groups[at];
        let path = &shards[matches[0].0].path;
        let rows = matches.iter().map(|&(_, row, _)| row).collect::<BTreeSet<_>>().into_iter().collect::<Vec<_>>();
        let names = retry_read(path, || row_keys_and_fingerprints::fingerprint_rows(path, &rows))?;
        let keys = retry_read(path, || Keys::read(path))?;
        let shard = path.strip_prefix(root)?.to_str().context("the path is not UTF-8")?;
        let line = |(_, row, each): &(usize, usize, PictureMatch)| {
            let (name, distance, at) = (&names[row], each.difference.distance.to_string(), row.to_string());
            let (label, likeness) = (&tests.labels[each.test], format!("{:.2}", each.difference.likeness));
            let detail_likeness = format!("{:.2}", each.difference.detail_likeness);
            let test_key = tests.keys.get(each.test);
            let kind = match &each.difference {
                _ if test_key == keys.get(*row) => "same file",
                difference if is_same_picture(difference) => "same picture",
                _ => "near copy",
            };
            let mut line = String::new();
            let named = [dataset, shard, &name.key, &name.fingerprint, "picture", label, &distance, &at];
            let test_key = test_key.to_string();
            row_keys_and_fingerprints::write_line(
                &[&named[..], &[&test_key, &likeness, &detail_likeness, kind]].concat(),
                &mut line,
            );
            (each.difference.is_same(), line)
        };
        Ok(matches.iter().map(line).collect())
    })?;
    let lists: Vec<(bool, String)> = lists.into_iter().collect::<Result<Vec<_>>>()?.into_iter().flatten().collect();
    let header =
        "dataset\tshard\tkey\trow_sha256\trole\ttest\tdistance\trow\ttest_key\tlikeness\tdetail_likeness\tkind\n";
    let mut written = 0;
    for (folder, is_same) in [(output.join("borderline"), false), (output.to_path_buf(), true)] {
        let lines = lists.iter().filter(|(same, _)| *same == is_same).map(|(_, line)| line.as_str());
        let table: String = std::iter::once(header).chain(lines).collect();
        // Before the list, whose file marks the dataset done, so a stopped run records it again.
        if is_same && let Some(record) = record.as_deref_mut() {
            record.append([table.as_str()])?;
        }
        fs::write(parquet_and_tar_shards::list_path(&folder, dataset), &table)?;
        written += table.len();
    }
    let cut: BTreeSet<_> =
        found.iter().filter(|(.., each)| each.difference.is_same()).map(|(shard, row, _)| (shard, row)).collect();
    // By test: its pictures found in training, and the pictures that are only borderline.
    let mut totals = BTreeMap::<&str, [BTreeSet<usize>; 2]>::new();
    for (_, _, each) in &found {
        let test = tests.labels[each.test].split(' ').next().unwrap();
        totals.entry(test).or_default()[!each.difference.is_same() as usize].insert(each.test);
    }
    let totals = totals.iter().map(|(test, [same, borderline])| {
        format!("{test} {} and {} borderline", same.len(), borderline.difference(same).count())
    });
    println!(
        "{dataset}\t{}\t{count}\t{unread}\t{}\t{seconds:.0}\t{:.0}\t{:.0}\t{written}\t{}",
        shards.len(),
        cut.len(),
        count as f64 / seconds,
        bytes as f64 / 1e6 / seconds,
        totals.collect::<Vec<_>>().join(", ")
    );
    Ok(())
}

fn check_pictures(arguments: &PictureArguments, pool: &mut fu::ThreadPool) -> Result<()> {
    let mut record = arguments.record.as_deref().map(Record::open).transpose()?;
    let datasets = parquet_and_tar_shards::unchecked_datasets(&arguments.root, &arguments.shards, &arguments.output)?;
    fs::create_dir_all(arguments.output.join("borderline"))?;

    let start = Instant::now();
    let tests = if let Some(count) = arguments.control {
        let shards = open_shards(&datasets.first().context("nothing to check")?.1, pool)?;
        Tests::new(altered_copies(&shards, count, pool)?, WINDOWS, COARSE_LIMIT)?
    } else if !arguments.own_tests.is_empty() {
        let shards = open_shards(&parquet_and_tar_shards::find_shards(&arguments.root, &arguments.own_tests)?, pool)?;
        Tests::new(read_own_tests(&shards, &arguments.root, pool)?, 1, SAME_PICTURE_COARSE_LIMIT)?
    } else {
        Tests::new(read_test_pictures(&arguments.tests, pool)?, WINDOWS, COARSE_LIMIT)?
    };
    println!("{} test pictures, {:.1} s", tests.labels.len(), start.elapsed().as_secs_f64());
    println!(
        "dataset\tshards\tpictures\tnot read\tto cut\tseconds\tpictures/s\tMB/s\tbytes written\ttest pictures found"
    );
    for (dataset, paths) in &datasets {
        let shards = open_shards(paths, pool)?;
        let record = record.as_mut();
        check_picture_dataset(arguments, dataset, &shards, &tests, pool, record).with_context(|| dataset.clone())?;
    }
    if let Some(record) = &record {
        record.print();
    }
    println!("peak memory {}", worker_pools_and_footprint::peak_memory()?);
    Ok(())
}

/// The key of every row; a key is a hash of the picture's file.
fn read_keys(path: &Path) -> Result<Keys> {
    let keys = Keys::read(path)?;
    ensure!(keys.iter().all(|key| !key.bytes.is_empty()), "a row has no key");
    Ok(keys)
}

/// The keys of every shard that the globs match under the root.
fn read_shard_keys(root: &Path, patterns: &[String], pool: &mut fu::ThreadPool) -> Result<Vec<(PathBuf, Keys)>> {
    let paths = parquet_and_tar_shards::find_shards(root, patterns)?;
    let keys = map_indices(pool, paths.len(), |at| retry_read(&paths[at], || read_keys(&paths[at])))?;
    paths.into_iter().zip(keys).map(|(path, keys)| Ok((path, keys?))).collect()
}

fn check_keys(arguments: &KeyArguments, pool: &mut fu::ThreadPool) -> Result<()> {
    let start = Instant::now();
    let tests = read_shard_keys(&arguments.root, &arguments.tests, pool)?;
    let mut places = HashMap::<row_keys_and_fingerprints::Key, (&str, usize)>::new();
    for (path, keys) in &tests {
        let shard = path.file_stem().and_then(|name| name.to_str()).context("no shard name")?;
        for (row, key) in keys.iter().enumerate() {
            places.entry(key).or_insert((shard, row));
        }
    }
    let train = read_shard_keys(&arguments.root, std::slice::from_ref(&arguments.train), pool)?;
    let dataset = arguments.train.split('/').next().context("no dataset")?;
    let lines = map_indices(pool, train.len(), |at| -> Result<_> {
        let (path, keys) = &train[at];
        let found: BTreeMap<usize, _> =
            keys.iter().enumerate().filter_map(|(row, key)| Some((row, places.get(&key)?))).collect();
        let names = retry_read(path, || {
            row_keys_and_fingerprints::fingerprint_rows(path, &found.keys().copied().collect::<Vec<_>>())
        })?;
        let shard = path.strip_prefix(&arguments.root)?.to_str().context("the path is not UTF-8")?;
        let mut lines = String::new();
        for (row, (test_shard, test_row)) in &found {
            let (name, test) = (&names[row], format!("{dataset} {test_shard} row {test_row}"));
            let fields = [dataset, shard, &name.key, &name.fingerprint, "picture", &test, "1.00", &row.to_string()];
            row_keys_and_fingerprints::write_line(&fields, &mut lines);
        }
        Ok((found.len(), lines))
    })?;
    let lines = lines.into_iter().collect::<Result<Vec<_>>>()?;
    let table: String = std::iter::once("dataset\tshard\tkey\trow_sha256\trole\ttest\tshare\trow\n")
        .chain(lines.iter().map(|(_, lines)| lines.as_str()))
        .collect();
    fs::create_dir_all(&arguments.output)?;
    fs::write(parquet_and_tar_shards::list_path(&arguments.output, dataset), &table)?;
    println!(
        "{dataset}: {} test rows hold {} pictures; {} of {} training rows show one of them; {} bytes written, {:.0} s, \
         peak memory {}",
        tests.iter().map(|(_, keys)| keys.len()).sum::<usize>(),
        places.len(),
        lines.iter().map(|(count, _)| count).sum::<usize>(),
        train.iter().map(|(_, keys)| keys.len()).sum::<usize>(),
        table.len(),
        start.elapsed().as_secs_f64(),
        worker_pools_and_footprint::peak_memory()?
    );
    Ok(())
}

/// Differing rows and missing shards printed for each list.
const DIFFERENCES_SHOWN: usize = 5;
/// The columns of a written list that are checked, the place of each row and its test picture's.
const WRITTEN_COLUMNS: [&str; 6] = ["shard", "row", "key", "test_key", "test_shard", "test_row"];

/// What the rekey's log says of a list it wrote: the list it read, and its count of each kind of
/// row in the log's words, as `rows kept` or `dropped, their rows are gone`.
struct Written {
    source: PathBuf,
    counts: Vec<(usize, String)>,
}

/// The last `written` line of the rekey's log for each list, by where it wrote the list.
fn read_listing(path: &Path) -> Result<HashMap<PathBuf, Written>> {
    let mut written = HashMap::new();
    for line in read_file(path)?.lines() {
        let fields: Vec<&str> = line.split('\t').collect();
        let [source, "written", counts @ .., output] = fields.as_slice() else { continue };
        let counts = counts.iter().map(|field| -> Result<_> {
            let (count, what) = field.split_once(' ').with_context(|| format!("{line:?} gives no count"))?;
            Ok((count.parse()?, what.to_string()))
        });
        let counts = counts.collect::<Result<_>>()?;
        written.insert(
            fs::canonicalize(output).unwrap_or_else(|_| output.into()),
            Written { source: source.into(), counts },
        );
    }
    Ok(written)
}

/// The rows of a list: a Parquet file's, or a tab-separated text's records but its header, each
/// ending at a line break outside quotes.
fn count_rows(path: &Path) -> Result<usize> {
    if path.extension().is_some_and(|extension| extension == "parquet") {
        let builder = ParquetRecordBatchReaderBuilder::try_new(File::open(path)?)?;
        return Ok(usize::try_from(builder.metadata().file_metadata().num_rows())?);
    }
    let text = read_file(path)?;
    let (mut records, mut start, mut is_quoted) = (0, 0, false);
    for (at, byte) in text.bytes().enumerate() {
        match byte {
            b'"' => is_quoted = !is_quoted,
            b'\n' if !is_quoted => (records, start) = (records + 1, at + 1),
            _ => {}
        }
    }
    records += usize::from(start < text.len());
    records.checked_sub(1).with_context(|| format!("{} has no header", path.display()))
}

/// A key as a list gives it or a shard holds it: a SHA-256, or an old key of 16 hex digits, which
/// a frozen test shard keeps.
#[derive(Clone, Copy, PartialEq, Eq)]
enum RowKey {
    Digest([u8; 32]),
    Old([u8; 16]),
}

impl fmt::Display for RowKey {
    fn fmt(&self, out: &mut fmt::Formatter) -> fmt::Result {
        match self {
            Self::Digest(digest) => out.write_str(&hex(digest)),
            Self::Old(old) => write!(out, "the old key {}", String::from_utf8_lossy(old)),
        }
    }
}

/// A key as a written list gives it, or why it is none.
type GivenKey = Result<RowKey, String>;
/// A shard's key at a row, or why it is none that a written list may name: a null, or a key of
/// another width.
type HeldKey = Result<RowKey, String>;

fn given_key(text: &str) -> GivenKey {
    let is_hex = text.bytes().all(|byte| byte.is_ascii_hexdigit());
    match (text.len(), <[u8; 16]>::try_from(text.as_bytes())) {
        (0, _) => Err("the list gives no key".into()),
        (_, Ok(old)) if is_hex => Ok(RowKey::Old(old)),
        (64, _) if is_hex => {
            let mut digest = [0; 32];
            for (at, byte) in digest.iter_mut().enumerate() {
                *byte = u8::from_str_radix(&text[2 * at..2 * at + 2], 16).expect("two hex digits");
            }
            Ok(RowKey::Digest(digest))
        }
        _ => Err(format!("the list gives {text:?}, no key of 64 or 16 hex digits")),
    }
}

fn hex(digest: &[u8]) -> String {
    let mut digits = vec![0; 2 * digest.len()];
    parquet_and_tar_shards::write_hex(digest, &mut digits);
    String::from_utf8(digits).expect("hex digits")
}

/// A row of a written list: its place, the key the list gives it, and its test picture's place and
/// key where the list names the test picture's shard.
struct WrittenRow {
    shard: String,
    row: usize,
    key: GivenKey,
    test: Option<(String, usize, GivenKey)>,
}

/// The texts of a written list's checked columns that it has, a binary key in hex digits and a null
/// empty.
fn read_written_columns(path: &Path) -> Result<[Option<Vec<String>>; 6]> {
    let mut columns: [Option<Vec<String>>; 6] = Default::default();
    match path.extension().and_then(|extension| extension.to_str()) {
        Some("tsv") => {
            let mut reader = csv::ReaderBuilder::new().delimiter(b'\t').from_path(path)?;
            let header = reader.headers()?.clone();
            let places = WRITTEN_COLUMNS.map(|name| header.iter().position(|field| field == name));
            for (column, place) in columns.iter_mut().zip(places) {
                *column = place.map(|_| Vec::new());
            }
            for record in reader.records() {
                let record = record?;
                for (column, place) in columns.iter_mut().zip(places) {
                    if let (Some(column), Some(place)) = (column, place) {
                        column.push(record.get(place).unwrap_or_default().to_string());
                    }
                }
            }
        }
        Some("parquet") => {
            for batch in ParquetRecordBatchReaderBuilder::try_new(File::open(path)?)?.build()? {
                let batch = batch?;
                for (column, name) in columns.iter_mut().zip(WRITTEN_COLUMNS) {
                    let Some(values) = batch.column_by_name(name) else { continue };
                    let texts: Vec<String> = match values.data_type() {
                        DataType::FixedSizeBinary(_) => {
                            values.as_fixed_size_binary().iter().map(|key| key.map(hex).unwrap_or_default()).collect()
                        }
                        DataType::Binary => {
                            values.as_binary::<i32>().iter().map(|key| key.map(hex).unwrap_or_default()).collect()
                        }
                        _ => {
                            let values = cast(values, &DataType::Utf8)?;
                            values.as_string::<i32>().iter().map(|text| text.unwrap_or_default().to_string()).collect()
                        }
                    };
                    column.get_or_insert_default().extend(texts);
                }
            }
        }
        _ => anyhow::bail!("{} is neither tab-separated nor Parquet", path.display()),
    }
    Ok(columns)
}

/// The rows of a written list, and how many test keys it gives with no shard to read them in.
fn read_written_list(path: &Path) -> Result<(Vec<WrittenRow>, usize)> {
    let [shards, rows, keys, test_keys, test_shards, test_rows] = read_written_columns(path)?;
    let (Some(shards), Some(rows), Some(keys)) = (shards, rows, keys) else {
        anyhow::bail!("{} lacks one of the columns shard, row and key", path.display())
    };
    let (mut written, mut skipped) = (Vec::with_capacity(rows.len()), 0);
    for (at, ((shard, row), key)) in shards.into_iter().zip(&rows).zip(&keys).enumerate() {
        let test_key = test_keys.as_ref().map(|keys| keys[at].as_str()).filter(|key| !key.is_empty());
        let test_place = test_shards.as_ref().zip(test_rows.as_ref()).map(|(shards, rows)| (&shards[at], &rows[at]));
        let test = match (test_key, test_place.filter(|(shard, _)| !shard.is_empty())) {
            (Some(key), Some((shard, row))) => Some((shard.clone(), row.parse()?, given_key(key))),
            (Some(_), None) => {
                skipped += 1;
                None
            }
            (None, _) => None,
        };
        let row = row.parse().with_context(|| format!("{}: the row {row:?}", path.display()))?;
        written.push(WrittenRow { shard, row, key: given_key(key), test });
    }
    Ok((written, skipped))
}

/// A shard's key column as it is stored, read from its footer and that column alone, or nothing
/// if it has none.
fn read_key_column(path: &Path) -> Result<Option<Vec<ArrayRef>>> {
    let builder = ParquetRecordBatchReaderBuilder::try_new(File::open(path)?)?;
    if builder.schema().column_with_name("key").is_none() {
        return Ok(None);
    }
    let mask = ProjectionMask::columns(builder.parquet_schema(), ["key"]);
    let batches = builder.with_projection(mask).build()?;
    Ok(Some(batches.map(|batch| Ok(batch?.column(0).clone())).collect::<Result<_>>()?))
}

/// The keys of some rows of a shard under the root, or why the shard is missing or its keys are
/// refused. `names::Keys` refuses a null and a digest of other than 32 bytes, so that no two rows
/// without a key compare equal; a text key other than an old one of 16 hex digits is refused here.
fn held_keys(root: &Path, shard: &str, rows: &BTreeSet<usize>) -> Result<HashMap<usize, HeldKey>, String> {
    let path = root.join(shard);
    if !path.is_file() {
        return Err("no such shard".into());
    }
    let columns = match retry_read(&path, || read_key_column(&path)) {
        Ok(Some(columns)) => columns,
        Ok(None) => return Err("shard missing a key column".into()),
        Err(error) => return Err(format!("not read: {error:#}")),
    };
    let mut keys = Keys::default();
    for column in &columns {
        keys.extend(column).map_err(|error| format!("its keys are refused: {error:#}"))?;
    }
    let held = |row: usize| -> HeldKey {
        if row >= keys.len() {
            return Err(format!("no row {row}, as it holds {}", keys.len()));
        }
        let key = keys.get(row);
        match (key.form, <[u8; 32]>::try_from(key.bytes), <[u8; 16]>::try_from(key.bytes)) {
            (KeyForm::Digest, Ok(digest), _) => Ok(RowKey::Digest(digest)),
            (KeyForm::Text, _, Ok(old)) if old.iter().all(u8::is_ascii_hexdigit) => Ok(RowKey::Old(old)),
            (KeyForm::Digest, ..) => Err(format!("a key of {} bytes", key.bytes.len())),
            (KeyForm::Text, ..) => Err(format!("a text key of {} bytes", key.bytes.len())),
        }
    };
    Ok(rows.iter().map(|&row| (row, held(row))).collect())
}

/// What one key that a list gives is against its shard's.
enum Outcome {
    Equal,
    OldEqual,
    Different,
    Missing,
}

/// The keys a list gives against its shards': equal digests, equal old keys its shards keep, and
/// the rest.
#[derive(Default)]
struct Tally {
    equal: usize,
    old_equal: usize,
    different: usize,
}

impl Tally {
    fn add(&mut self, outcome: Outcome) {
        match outcome {
            Outcome::Equal => self.equal += 1,
            Outcome::OldEqual => self.old_equal += 1,
            Outcome::Different => self.different += 1,
            Outcome::Missing => {}
        }
    }
}

/// What a written list holds against its source, the rekey's counts, and the keys of its shards.
#[derive(Default)]
struct ListCheck {
    source: PathBuf,
    rows_in: usize,
    /// The rekey's count of each kind of row, in its log's words.
    counts: Vec<(usize, String)>,
    kept: usize,
    dropped: usize,
    /// The rows and the test keys that the rekey kept as they were, which may keep old keys.
    kept_old: usize,
    kept_old_tests: usize,
    read_back: usize,
    keys: Tally,
    test_keys: Tally,
    /// The first rows whose keys differ: shard, row and why.
    shown: Vec<String>,
    /// The shards that the list names and the root lacks, with why.
    missing: BTreeMap<String, String>,
    rows_in_missing: usize,
    test_skipped: usize,
}

impl ListCheck {
    fn is_counted(&self) -> bool {
        self.rows_in == self.kept + self.dropped && self.read_back == self.kept
    }

    /// Whether no more old keys are equal than the rekey kept rows and test keys as they were.
    fn is_kept_old(&self) -> bool {
        self.keys.old_equal <= self.kept_old && self.test_keys.old_equal <= self.kept_old_tests
    }

    fn holds(&self) -> bool {
        let is_equal = self.keys.different + self.test_keys.different + self.missing.len() == 0;
        self.is_counted() && self.is_kept_old() && is_equal
    }

    /// One key the list gives against the shard's, keeping the first differences to show.
    fn compare(
        &mut self,
        shard: &str,
        row: usize,
        given: &GivenKey,
        held: &Result<HashMap<usize, HeldKey>, String>,
    ) -> Outcome {
        let held = match held {
            Ok(keys) => &keys[&row],
            Err(why) => {
                self.missing.entry(shard.to_string()).or_insert_with(|| why.clone());
                self.rows_in_missing += 1;
                return Outcome::Missing;
            }
        };
        let why = match (given, held) {
            (Ok(RowKey::Digest(given)), Ok(RowKey::Digest(held))) if given == held => return Outcome::Equal,
            (Ok(RowKey::Old(given)), Ok(RowKey::Old(held))) if given == held => return Outcome::OldEqual,
            (Err(why), _) => why.clone(),
            (Ok(_), Err(why)) => format!("the shard holds {why}"),
            (Ok(given), Ok(held)) => format!("the list gives {given}, the shard holds {held}"),
        };
        if self.shown.len() < DIFFERENCES_SHOWN {
            self.shown.push(format!("{shard}\t{row}\t{why}"));
        }
        Outcome::Different
    }

    fn print(&self, list: &Path) {
        let (name, verdict) = (list.display(), |holds: bool| if holds { "holds" } else { "fails" });
        let counts: Vec<String> = self.counts.iter().map(|(count, what)| format!("{count} {what}")).collect();
        println!("{name}\tsource {}\t{} rows in\t{}", self.source.display(), self.rows_in, counts.join("\t"));
        println!(
            "{name}\tcount {}\t{} rows in = {} kept + {} dropped\t{} rows read back = {} kept",
            verdict(self.is_counted()),
            self.rows_in,
            self.kept,
            self.dropped,
            self.read_back,
            self.kept
        );
        let (keys, tests) = (&self.keys, &self.test_keys);
        println!(
            "{name}\tkeys {}\t{} rows read back\t{} keys equal\t{} old keys kept, equal, of {} kept as they were\t\
             {} keys different\t{} shards missing, holding {} rows",
            verdict(self.holds()),
            self.read_back,
            keys.equal,
            keys.old_equal,
            self.kept_old,
            keys.different,
            self.missing.len(),
            self.rows_in_missing
        );
        println!(
            "{name}\ttest keys\t{} equal\t{} old keys kept, equal, of {} test pictures kept\t{} different\t\
             {} skipped with no shard",
            tests.equal, tests.old_equal, self.kept_old_tests, tests.different, self.test_skipped
        );
        for line in &self.shown {
            println!("{name}\tdifferent\t{line}");
        }
        for (shard, why) in self.missing.iter().take(DIFFERENCES_SHOWN) {
            println!("{name}\tmissing\t{shard}\t{why}");
        }
    }
}

/// Checks each written list: that its source's rows are the rows the rekey kept and dropped, that
/// it holds the rows kept, and that each key it gives is its shard's, every shard read once.
fn verify_lists(arguments: &ListArguments, pool: &mut fu::ThreadPool) -> Result<Vec<ListCheck>> {
    let listing = read_listing(&arguments.listing)?;
    let mut lists = Vec::with_capacity(arguments.lists.len());
    for path in &arguments.lists {
        let place = fs::canonicalize(path).with_context(|| path.display().to_string())?;
        let written = listing.get(&place).with_context(|| format!("the rekey's log wrote no {}", path.display()))?;
        let mirrored = Path::new("lists").join(written.source.strip_prefix("/").unwrap_or(&written.source));
        ensure!(place.ends_with(&mirrored), "{} is not {} under lists/", path.display(), written.source.display());
        lists.push((written, read_written_list(path)?));
    }
    let mut wanted = BTreeMap::<&str, BTreeSet<usize>>::new();
    for (_, (rows, _)) in &lists {
        for listed in rows {
            wanted.entry(&listed.shard).or_default().insert(listed.row);
            if let Some((shard, at, _)) = &listed.test {
                wanted.entry(shard).or_default().insert(*at);
            }
        }
    }
    let wanted: Vec<(&str, BTreeSet<usize>)> = wanted.into_iter().collect();
    let held = map_indices(pool, wanted.len(), |at| held_keys(&arguments.root, wanted[at].0, &wanted[at].1))?;
    let held: HashMap<&str, _> = wanted.iter().map(|(shard, _)| *shard).zip(held).collect();

    let mut checks = Vec::with_capacity(lists.len());
    for (written, (rows, test_skipped)) in &lists {
        let counts = written.counts.clone();
        let counted = |is_counted: fn(&str) -> bool| {
            counts.iter().filter(|(_, what)| is_counted(what)).map(|(count, _)| count).sum()
        };
        let (kept, dropped) = (counted(|what| what == "rows kept"), counted(|what| what.starts_with("dropped")));
        let kept_old = counted(|what| what.starts_with("kept as they were"));
        let kept_old_tests = counted(|what| what == "test pictures kept");
        let source = written.source.clone();
        let rows_in = count_rows(&source).with_context(|| source.display().to_string())?;
        let mut check = ListCheck {
            source,
            rows_in,
            counts,
            kept,
            dropped,
            kept_old,
            kept_old_tests,
            read_back: rows.len(),
            test_skipped: *test_skipped,
            ..Default::default()
        };
        for listed in rows {
            let outcome = check.compare(&listed.shard, listed.row, &listed.key, &held[listed.shard.as_str()]);
            check.keys.add(outcome);
            let Some((shard, at, key)) = &listed.test else { continue };
            let outcome = check.compare(shard, *at, key, &held[shard.as_str()]);
            check.test_keys.add(outcome);
        }
        checks.push(check);
    }
    Ok(checks)
}

fn check_lists(arguments: &ListArguments, pool: &mut fu::ThreadPool) -> Result<()> {
    let start = Instant::now();
    let checks = verify_lists(arguments, pool)?;
    for (check, list) in checks.iter().zip(&arguments.lists) {
        check.print(list);
    }
    let failing = checks.iter().filter(|check| !check.holds()).count();
    println!(
        "{} lists\t{failing} failing\tpeak memory {}\t{:.1} s",
        checks.len(),
        worker_pools_and_footprint::peak_memory()?,
        start.elapsed().as_secs_f64()
    );
    ensure!(failing == 0, "{failing} of {} lists fail their checks", checks.len());
    Ok(())
}

/// Seeds the hash that tells texts apart and ranks them for the samples.
const SEED: u64 = 0;
/// How many of the most repeated texts are printed, and how many samples.
const SHOWN: usize = 10;

/// A column of texts, or of lists of texts, as `TextColumn` reads them.
fn holds_texts(field: &Field) -> bool {
    match field.data_type() {
        DataType::List(item) => item.data_type().is_string(),
        kind => kind.is_string(),
    }
}

/// The texts of a column, or those its lists hold.
fn texts_of(column: &ArrayRef) -> Result<ArrayRef> {
    Ok(match column.as_list_opt::<i32>() {
        Some(lists) => {
            let offsets = lists.value_offsets();
            let (start, end) = (usize::try_from(offsets[0])?, usize::try_from(offsets[lists.len()])?);
            lists.values().slice(start, end - start)
        }
        None => column.clone(),
    })
}

/// A distinct text: where its bytes lie, how often it came, and the next one of the same hash.
struct Text {
    hash: u64,
    start: usize,
    length: usize,
    count: u64,
    next: Option<u32>,
}

/// Every distinct text of a column once.
#[derive(Default)]
struct Distinct {
    /// The first text of each hash, from which the others of that hash chain.
    firsts: HashMap<u64, u32>,
    texts: Vec<Text>,
    bytes: Vec<u8>,
}

impl Distinct {
    fn insert(&mut self, hash: u64, text: &[u8]) -> Result<()> {
        let fresh = u32::try_from(self.texts.len())?;
        let mut link = match self.firsts.entry(hash) {
            hash_map::Entry::Occupied(first) => Some(*first.get()),
            hash_map::Entry::Vacant(vacant) => {
                vacant.insert(fresh);
                None
            }
        };
        while let Some(at) = link {
            let known = &mut self.texts[at as usize];
            if self.bytes[known.start..][..known.length] == *text {
                known.count += 1;
                return Ok(());
            }
            link = known.next;
            if link.is_none() {
                known.next = Some(fresh);
            }
        }
        self.texts.push(Text { hash, start: self.bytes.len(), length: text.len(), count: 1, next: None });
        self.bytes.extend_from_slice(text);
        Ok(())
    }

    fn text(&self, at: usize) -> Result<&str> {
        let text = &self.texts[at];
        Ok(std::str::from_utf8(&self.bytes[text.start..][..text.length])?)
    }

    /// The places of the `SHOWN` texts that come first by `key`, first first.
    fn first_by<Key: Ord>(&self, key: impl Fn(&Text) -> Key) -> Vec<usize> {
        let mut first = BinaryHeap::with_capacity(SHOWN + 1);
        for (at, text) in self.texts.iter().enumerate() {
            first.push((key(text), at));
            if first.len() > SHOWN {
                first.pop();
            }
        }
        first.into_sorted_vec().into_iter().map(|(_, at)| at).collect()
    }
}

/// The entropy of the bytes taken one at a time, in nats: the least loss a model reaches that knows
/// only how often each byte comes.
fn unigram_entropy(counts: &[u64; 256]) -> f64 {
    let total = counts.iter().sum::<u64>() as f64;
    let shares = counts.iter().filter(|&&count| count > 0).map(|&count| count as f64 / total);
    shares.map(|share| -share * share.ln()).sum()
}

/// What a column holds, over every shard.
struct Profile {
    name: String,
    texts: u64,
    missing: u64,
    /// Of the texts' lengths in bytes, and of their squares.
    sum: u128,
    sum_of_squares: u128,
    shortest: u32,
    longest: u32,
    /// How often each byte comes.
    byte_counts: [u64; 256],
    distinct: Distinct,
}

impl Profile {
    fn new(name: String) -> Self {
        Self {
            name,
            texts: 0,
            missing: 0,
            sum: 0,
            sum_of_squares: 0,
            shortest: u32::MAX,
            longest: 0,
            byte_counts: [0; 256],
            distinct: Distinct::default(),
        }
    }

    /// Adds the texts of one batch, measuring them into `lengths`.
    fn add(&mut self, texts: &ArrayRef, lengths: &mut Vec<u32>) -> Result<()> {
        let column = TextColumn::new(texts)?;
        lengths.clear();
        for at in (0..texts.len()).filter(|&at| texts.is_valid(at)) {
            let text = column.bytes(at);
            lengths.push(u32::try_from(text.len())?);
            self.distinct.insert(sz::hash_with_seed(text, SEED), text)?;
            for &byte in text {
                self.byte_counts[usize::from(byte)] += 1;
            }
        }
        self.missing += texts.null_count() as u64;
        if lengths.is_empty() {
            return Ok(());
        }
        self.texts += lengths.len() as u64;
        let (sum, sum_of_squares) = <u32 as nk::ReduceMoments>::reduce_moments(lengths, size_of::<u32>())?;
        self.sum += sum as u128;
        self.sum_of_squares += sum_of_squares as u128;
        if let Some(extremes) = <u32 as nk::ReduceMinMax>::reduce_minmax(lengths, size_of::<u32>())? {
            self.shortest = self.shortest.min(extremes.min_value);
            self.longest = self.longest.max(extremes.max_value);
        }
        Ok(())
    }

    fn print(&self) -> Result<()> {
        let (name, texts, missing) = (&self.name, self.texts, self.missing);
        if texts == 0 {
            println!("{name}\ttexts 0\tmissing {missing}");
            return Ok(());
        }
        let mean = self.sum as f64 / texts as f64;
        // The variance times the count squared, exact in integers.
        let spread = texts as u128 * self.sum_of_squares - self.sum * self.sum;
        let deviation = (spread as f64).sqrt() / texts as f64;
        let (shortest, longest, distinct) = (self.shortest, self.longest, self.distinct.texts.len());
        let share = 100.0 * distinct as f64 / texts as f64;
        println!(
            "{name}\ttexts {texts}\tmissing {missing}\tbytes mean {mean:.1} deviation {deviation:.1} minimum \
             {shortest} maximum {longest}\tdistinct {distinct}, {share:.2}%"
        );
        let entropy = unigram_entropy(&self.byte_counts);
        println!("{name}\tunigram entropy {entropy:.4} nats, {:.4} bits a byte", entropy / std::f64::consts::LN_2);
        for at in self.distinct.first_by(|text| Reverse(text.count)) {
            let count = self.distinct.texts[at].count;
            if count > 1 {
                println!("{name}\trepeated {count}\t{:?}", self.distinct.text(at)?);
            }
        }
        for at in self.distinct.first_by(|text| text.hash) {
            println!("{name}\tsample\t{:?}", self.distinct.text(at)?);
        }
        Ok(())
    }
}

fn profile_texts(arguments: &ProfileArguments) -> Result<()> {
    let mut footprint = worker_pools_and_footprint::Footprint::start();
    let is_chosen =
        |name: &str| arguments.columns.as_ref().is_none_or(|columns| columns.iter().any(|column| column == name));
    let (mut profiles, mut lengths) = (Vec::<Profile>::new(), Vec::new());
    for path in parquet_and_tar_shards::find_shards(Path::new(""), &arguments.shards)? {
        let builder = retry_read(&path, || Ok(ParquetRecordBatchReaderBuilder::try_new(File::open(&path)?)?))?;
        let schema = builder.schema().clone();
        let roots: Vec<usize> = (0..schema.fields().len())
            .filter(|&at| holds_texts(schema.field(at)) && is_chosen(schema.field(at).name()))
            .collect();
        let parquet = builder.parquet_schema();
        let chunks = builder.metadata().row_groups().iter().flat_map(|group| group.columns().iter().enumerate());
        let projected = chunks.filter(|(leaf, _)| roots.contains(&parquet.get_column_root_idx(*leaf)));
        footprint.read += projected.map(|(_, chunk)| u64::try_from(chunk.compressed_size())).sum::<Result<u64, _>>()?;
        let mask = ProjectionMask::roots(parquet, roots.iter().copied());
        for batch in builder.with_projection(mask).build()? {
            let batch = batch?;
            for (field, column) in batch.schema().fields().iter().zip(batch.columns()) {
                let at = match profiles.iter().position(|profile| profile.name == *field.name()) {
                    Some(at) => at,
                    None => {
                        profiles.push(Profile::new(field.name().clone()));
                        profiles.len() - 1
                    }
                };
                profiles[at].add(&texts_of(column)?, &mut lengths)?;
            }
        }
    }
    for profile in &profiles {
        profile.print()?;
    }
    footprint.print()
}

fn main() -> Result<()> {
    let Arguments { verb, threads } = Arguments::parse();
    match verb {
        Verb::Text(arguments) => {
            check_texts(&arguments, &FoldTable::new(), &mut worker_pools_and_footprint::spawn(threads)?)
        }
        Verb::Pictures(arguments) => check_pictures(&arguments, &mut worker_pools_and_footprint::spawn(threads)?),
        Verb::Keys(arguments) => check_keys(&arguments, &mut worker_pools_and_footprint::spawn(threads)?),
        Verb::Lists(arguments) => check_lists(&arguments, &mut worker_pools_and_footprint::spawn(threads)?),
        Verb::Record(arguments) => record_lists(&arguments),
        Verb::Profile(arguments) => profile_texts(&arguments),
    }
}

#[cfg(test)]
mod tests {
    use arrow::array::{FixedSizeBinaryArray, ListBuilder, StringArray, StringBuilder, UInt64Array};

    use super::*;

    #[test]
    fn outputs_come_in_the_order_of_their_indices() {
        let mut pool = worker_pools_and_footprint::spawn(NonZeroUsize::new(3)).unwrap();
        let outputs = map_indices_with_scratch(&mut pool, 1000, Vec::new, |done: &mut Vec<usize>, at| {
            done.push(at);
            at
        });
        assert!(outputs.unwrap().into_iter().eq(0..1000));
    }

    #[test]
    fn a_quoted_key_with_a_line_break_is_one_record() {
        let list = "a\tb\t\"two\nlines\"\td\te\tf\t1.00\t17\na\tb\tc\td\te\tf\t0.90\n";
        assert_eq!(first_fields(list), ["a\tb\t\"two\nlines\"\td\te\tf\t1.00", "a\tb\tc\td\te\tf\t0.90"]);
    }

    #[test]
    fn a_record_gains_only_the_rows_it_lacks_and_keeps_its_lines() {
        let folder = tempfile::tempdir().unwrap();
        let path = folder.path().join("overlap-keys.tsv");
        let known = "a\tb\tk\tf\ttext\tt\t1.00\n";
        fs::write(&path, known).unwrap();
        let list = "dataset\tshard\tkey\trow_sha256\trole\ttest\tshare\trow\n\
                    a\tb\tk\tf\ttext\tt\t1.00\t3\na\tb\tl\tg\ttext\tt\t0.80\t4\n";
        let mut record = Record::open(&path).unwrap();
        record.append([list, list]).unwrap();
        assert_eq!(fs::read_to_string(&path).unwrap(), format!("{known}a\tb\tl\tg\ttext\tt\t0.80\n"));
        assert_eq!((record.before, record.known.len()), (1, 2));
    }

    fn write_parquet(path: &Path, columns: Vec<(&str, ArrayRef)>) {
        fs::create_dir_all(path.parent().unwrap()).unwrap();
        let batch = RecordBatch::try_from_iter(columns).unwrap();
        let mut writer =
            parquet::arrow::ArrowWriter::try_new(File::create(path).unwrap(), batch.schema(), None).unwrap();
        writer.write(&batch).unwrap();
        writer.close().unwrap();
    }

    #[test]
    fn a_refused_shard_is_read_once_and_a_failed_read_again() {
        let folder = tempfile::tempdir().unwrap();
        let path = folder.path().join("keyless.parquet");
        let keys = FixedSizeBinaryArray::try_from_sparse_iter_with_size([None::<[u8; 32]>].into_iter(), 32).unwrap();
        write_parquet(&path, vec![("key", Arc::new(keys) as ArrayRef)]);
        let mut attempts = 0;
        let read = retry_read(&path, || {
            attempts += 1;
            Keys::read(&path)
        });
        assert_eq!((attempts, read.err().map(|error| error.to_string())), (1, Some("a row has no key".to_string())));
        let changed = anyhow::Error::from(std::io::Error::other("the object changed")).context("a shard");
        assert!(is_read_failure(&changed));
    }

    #[test]
    fn a_written_list_holds_only_with_its_source_count_and_its_shards_keys() {
        let folder = tempfile::tempdir().unwrap();
        let (root, state) = (folder.path().join("bucket"), folder.path().join("state"));
        let digests: Vec<[u8; 32]> = (0..5u8).map(|at| sz::SHA256::hash(&[at])).collect();
        let keys = |keys: Vec<Option<[u8; 32]>>| -> ArrayRef {
            Arc::new(FixedSizeBinaryArray::try_from_sparse_iter_with_size(keys.into_iter(), 32).unwrap())
        };
        let first = keys(digests[..4].iter().copied().map(Some).collect());
        write_parquet(&root.join("set/v4/train/shard-0.parquet"), vec![("key", first)]);
        write_parquet(&root.join("set/v4/train/shard-1.parquet"), vec![("key", keys(vec![Some(digests[4])]))]);
        write_parquet(&root.join("set/v4/train/keyless.parquet"), vec![("key", keys(vec![None]))]);
        let captions: ArrayRef = Arc::new(StringArray::from(vec!["a caption"]));
        write_parquet(&root.join("set/v4/train/unkeyed.parquet"), vec![("caption", captions)]);
        let old = "00000000000000aa";
        let frozen: ArrayRef = Arc::new(StringArray::from(vec![old]));
        write_parquet(&root.join("set/v4/test/frozen.parquet"), vec![("key", frozen)]);

        let mut log = String::new();
        let mut list = |name: &str, source_rows: usize, [kept, dropped, kept_old]: [usize; 3]| {
            let source = folder.path().join("sources").join(name);
            fs::create_dir_all(source.parent().unwrap()).unwrap();
            if name.ends_with(".tsv") {
                fs::write(
                    &source,
                    "shard\trow\n".to_string() + &"set/v4/train/shard-0.parquet\t0\n".repeat(source_rows),
                )
                .unwrap();
            } else {
                write_parquet(&source, vec![("row", Arc::new(UInt64Array::from(vec![0; source_rows])) as ArrayRef)]);
            }
            let output = state.join("lists").join(source.strip_prefix("/").unwrap());
            fs::create_dir_all(output.parent().unwrap()).unwrap();
            log += &format!(
                "{}\twritten\t{kept} rows kept\t{dropped} dropped, their rows are gone\t{kept_old} kept as they were, \
                 their shards keep their keys\t0 test pictures kept\t{}\n",
                source.display(),
                output.display()
            );
            output
        };
        let (shard, other, test) =
            ("set/v4/train/shard-0.parquet", "set/v4/train/shard-1.parquet", "set/v4/test/frozen.parquet");
        let matching = list("matching.tsv", 4, [3, 1, 1]);
        let (zero, two, one) = (hex(&digests[0]), hex(&digests[2]), hex(&digests[1]));
        let header = "shard\trow\tkey\ttest_key\ttest_shard\ttest_row";
        let rows = format!("{shard}\t0\t{zero}\t{one}\t{shard}\t1\n{shard}\t2\t{two}\t\t\t\n{test}\t0\t{old}\t\t\t\n");
        fs::write(&matching, format!("{header}\n{rows}")).unwrap();
        let wrong = list("wrong.tsv", 5, [5, 0, 0]);
        let three = hex(&digests[3]);
        let (keyless, unkeyed, gone) =
            ("set/v4/train/keyless.parquet", "set/v4/train/unkeyed.parquet", "set/v4/train/gone.parquet");
        let rows = format!(
            "{shard}\t1\t{three}\n{keyless}\t0\t\n{unkeyed}\t0\t{zero}\n{gone}\t0\t{zero}\n{shard}\t3\t{old}\n"
        );
        fs::write(&wrong, format!("shard\trow\tkey\n{rows}")).unwrap();
        let short = list("short.parquet", 3, [2, 0, 0]);
        write_parquet(
            &short,
            vec![
                ("shard", Arc::new(StringArray::from(vec![shard, other])) as ArrayRef),
                ("row", Arc::new(UInt64Array::from(vec![3, 0]))),
                ("key", keys(vec![Some(digests[3]), Some(digests[4])])),
                ("test_key", keys(vec![Some(digests[0]), None])),
            ],
        );
        let listing = folder.path().join("rekey.log");
        fs::write(&listing, &log).unwrap();

        let arguments = ListArguments { root, listing, lists: vec![matching, wrong, short] };
        let checks =
            verify_lists(&arguments, &mut worker_pools_and_footprint::spawn(NonZeroUsize::new(2)).unwrap()).unwrap();
        let summary = |check: &ListCheck| {
            let (keys, tests) = (&check.keys, &check.test_keys);
            let found =
                [keys.equal, keys.old_equal, keys.different, check.missing.len(), tests.equal, check.test_skipped];
            (check.is_counted(), check.holds(), found)
        };
        assert_eq!(
            checks.iter().map(summary).collect::<Vec<_>>(),
            [(true, true, [2, 1, 0, 0, 1, 0]), (true, false, [0, 0, 2, 3, 0, 0]), (false, false, [2, 0, 0, 0, 0, 1]),]
        );
        let shown = [
            format!("{shard}\t1\tthe list gives {three}, the shard holds {one}"),
            format!("{shard}\t3\tthe list gives the old key {old}, the shard holds {three}"),
        ];
        assert_eq!(checks[1].shown, shown);
        let missing = [
            (gone, "no such shard"),
            (keyless, "its keys are refused: a row has no key"),
            (unkeyed, "shard missing a key column"),
        ];
        let missing = missing.map(|(shard, why)| (shard.to_string(), why.to_string()));
        assert_eq!(checks[1].missing, BTreeMap::from(missing));
    }

    const RIVER: &str = "The River Orwell flows through Suffolk from Ipswich to the sea at Felixstowe, where in 1887 a dock \
                         was opened, and it is crossed by a bridge of 1,287 metres.";

    fn find(test: &str, training: &str) -> Option<TextMatch> {
        find_kind(RowKind::Passage, test, training)
    }

    fn find_kind(kind: RowKind, test: &str, training: &str) -> Option<TextMatch> {
        let test = TestText { label: "test".into(), text: test.into(), kind, longest_whole: 700, function: None };
        let (table, mut pool) = (FoldTable::new(), worker_pools_and_footprint::spawn(NonZeroUsize::new(2)).unwrap());
        let index = Index::new(vec![test], &table, &mut pool).unwrap();
        index.matches(&[training], false, &mut SearchScratch::default()).next()
    }

    #[test]
    fn a_footnote_mark_and_a_title_do_not_hide_a_copy() {
        let training = format!("Orwell (river)\n{}", RIVER.replace("sea", "sea[3]").replace("1,287", "1287"));
        let expected = TextMatch { label: "test".into(), share: WHOLE.into(), weakness: None };
        assert_eq!(find(RIVER, &training), Some(expected));
    }

    #[test]
    fn a_short_name_is_weak_and_found_only_whole() {
        assert_eq!(find("Felixstowe Dock", "felixstowe  dock!").unwrap().weakness, Some(COPY_OF_SHORT_TEXT));
        assert_eq!(find("Felixstowe Dock", RIVER), None);
    }

    #[test]
    fn a_phrase_is_weak_only_inside_a_text_over_twice_as_long() {
        let phrase = "flows through Suffolk from Ipswich to the sea";
        assert_eq!(find(phrase, RIVER).unwrap().weakness, Some(PHRASE_IN_LONGER_TEXT));
        assert_eq!(find(phrase, &format!("It {phrase}.")).unwrap().weakness, None);
    }

    #[test]
    fn four_fifths_of_the_pieces_are_a_copy_and_79_percent_are_not() {
        // 100 pieces: letters that never repeat a run of 30, so the first n pieces are 5n + 25
        // letters.
        let mut state = 7u32;
        let letters: String = (0..525)
            .map(|_| {
                state = state.wrapping_mul(1_103_515_245).wrapping_add(12_345);
                (b'a' + (state >> 16) as u8 % 26) as char
            })
            .collect();
        assert_eq!(find(&letters, &letters[..5 * 80 + 25]).unwrap().share, "0.80");
        assert_eq!(find(&letters, &letters[..5 * 79 + 25]), None);
    }

    #[test]
    fn other_numbers_are_a_copy_only_beside_a_long_run() {
        let weakness = |training: &str| find(RIVER, training).unwrap().weakness;
        assert_eq!(weakness(&RIVER.replace("1,287", "1,300")), Some(COPY_WITH_OTHER_NUMBERS));
        assert_eq!(weakness(&RIVER.replace("Suffolk", "Suffolk 7").replace("1887", "1978")), Some(OTHER_NUMBERS));
    }

    #[test]
    fn an_abstract_cut_short_is_a_copy() {
        let short = &RIVER[..100];
        assert_eq!(find(RIVER, short), None);
        assert_eq!(find_kind(RowKind::Paper, RIVER, short).unwrap().weakness, None);
    }

    /// A picture whose brightness at a point, both from 0 to 1, is `shade`.
    fn draw(width: usize, height: usize, shade: impl Fn(f64, f64) -> f64, sums: &mut Vec<u32>) -> Picture {
        let pixels: Vec<u8> = (0..width * height)
            .map(|at| ((at % width) as f64 / width as f64, (at / width) as f64 / height as f64))
            .map(|(x, y)| (shade(x, y) * 255.0) as u8)
            .collect();
        Picture::new(&pixels, width, height, sums)
    }

    fn is_same(left: &Picture, right: &Picture, sums: &[u32]) -> bool {
        let whole = left.hash(0, sums).unwrap();
        (0..WINDOWS).any(|window| Difference::new(&whole, &right.hash(window, sums).unwrap()).unwrap().is_same())
    }

    /// The cosine of steps as a loop over the cells, in `f64`.
    fn cosine_of_cells(left: &[f32; FINE * FINE], right: &[f32; FINE * FINE]) -> f64 {
        let (mut product, mut left_square, mut right_square) = (0.0, 0.0, 0.0);
        for cell in 0..FINE * FINE {
            for (next, is_inside) in [(cell + 1, cell % FINE + 1 < FINE), (cell + FINE, cell / FINE + 1 < FINE)] {
                if is_inside {
                    let (left, right) = ((left[next] - left[cell]) as f64, (right[next] - right[cell]) as f64);
                    product += left * right;
                    left_square += left * left;
                    right_square += right * right;
                }
            }
        }
        product / (left_square * right_square).sqrt().max(1.0)
    }

    #[test]
    fn a_smaller_darker_cut_copy_is_the_same_picture() {
        let mut sums = Vec::new();
        let shade = |x: f64, y: f64| 0.5 + 0.25 * (9.0 * x + 4.0 * y).sin() + 0.25 * (5.0 * x * y - 11.0 * y).cos();
        let copy = draw(150, 100, |x, y| 0.7 * shade(0.05 + 0.9 * x, 0.05 + 0.9 * y), &mut sums);
        let original = draw(600, 400, shade, &mut sums);
        assert!(is_same(&copy, &original, &sums));
    }

    #[test]
    fn two_skies_with_other_birds_are_not() {
        let mut sums = Vec::new();
        let mut sky = |bird_x: f64, bird_y: f64| {
            let shade = move |x: f64, y: f64| {
                let is_bird = (x - bird_x).abs() < 0.05 && (y - bird_y).abs() < 0.05;
                if is_bird { 0.0 } else { 0.4 + 0.3 * y + 0.1 * x }
            };
            draw(300, 200, shade, &mut sums)
        };
        let (left, right) = (sky(0.3, 0.3), sky(0.7, 0.6));
        assert!(Difference::new(&left.hash(0, &sums).unwrap(), &right.hash(0, &sums).unwrap()).unwrap().distance < 90);
        assert!(!is_same(&left, &right, &sums));
    }

    #[test]
    fn a_broken_picture_does_not_hide_the_copy_after_it() {
        let (width, height) = (300, 200);
        let pixels: Vec<u8> = (0..width * height * 3)
            .map(|at| (128.0 + 100.0 * ((at / 3 % width) as f64 / 17.0 + (at / 3 / width) as f64 / 11.0).sin()) as u8)
            .collect();
        let mut compressor = Compressor::new().unwrap();
        compressor.set_quality(90).unwrap();
        let image = Image { pixels: pixels.as_slice(), width, pitch: width * 3, height, format: PixelFormat::RGB };
        let jpeg = compressor.compress_to_vec(image).unwrap();

        let (mut decompressor, mut scratch) = (Decompressor::new().unwrap(), PictureScratch::default());
        let test = decode(&jpeg, &mut decompressor, &mut scratch).unwrap();
        let test = test_picture("test item 0".into(), (KeyForm::Text, b"0".to_vec()), &test, &scratch.sums, WINDOWS);
        let tests = Tests::new(vec![test.unwrap()], WINDOWS, COARSE_LIMIT).unwrap();
        scratch.sums.clear();
        assert!(decode(b"\xff\xd8\xff broken", &mut decompressor, &mut scratch).is_err());
        let copy = decode(&jpeg, &mut decompressor, &mut scratch).unwrap();
        let found = tests.near(&[(7, copy)], &scratch.sums, &mut NearScratch::default()).unwrap();
        assert_eq!(
            found.iter().map(|(row, each)| (*row, each.test, each.difference.distance)).collect::<Vec<_>>(),
            [(7, 0, 0)]
        );
    }

    #[test]
    fn likeness_is_the_cosine_of_steps_and_nothing_for_a_flat_window() {
        let sloped: [f32; FINE * FINE] = std::array::from_fn(|cell| (cell % FINE) as f32 * 3.0 + (cell / FINE) as f32);
        let rippled = std::array::from_fn(|cell| 128.0 + 40.0 * (cell as f32 * 0.7).sin());
        let faint = std::array::from_fn(|cell| 90.0 + 0.002 * (cell % 7) as f32);
        let flat = [77.0; FINE * FINE];
        for (left, right) in
            [(&sloped, &rippled), (&rippled, &rippled), (&faint, &rippled), (&faint, &faint), (&flat, &flat)]
        {
            let likeness = Steps::new(left).unwrap().likeness(&Steps::new(right).unwrap()).unwrap();
            assert!((likeness - cosine_of_cells(left, right)).abs() < 1e-6, "{likeness}");
        }
        assert_eq!(Steps::new(&flat).unwrap().likeness(&Steps::new(&flat).unwrap()).unwrap(), 0.0);
    }

    #[test]
    fn packed_coarse_distances_count_the_bits_that_differ() {
        let words =
            |at: usize, seed: u64| [1, 2].map(|word| sz::hash_with_seed((at as u64).to_le_bytes(), seed + word));
        // The old words' bytes, as `differences` lays the same bits out.
        let bits =
            |words: [u64; 2]| -> Coarse { std::array::from_fn(|at| nk::u1x8(words[at / 8].to_le_bytes()[at % 8])) };
        let (others, hashes) = ((0..BLOCK + 100).map(|at| words(at, 10)), (0..TILE + 7).map(|at| words(at, 20)));
        let (others, hashes): (Vec<_>, Vec<_>) = (others.collect(), hashes.collect());
        let limit = 56;
        let mut expected = Vec::new();
        for (at, hash) in hashes.iter().enumerate() {
            for (place, other) in others.iter().enumerate() {
                let distance = (hash[0] ^ other[0]).count_ones() + (hash[1] ^ other[1]).count_ones();
                if distance <= limit {
                    expected.push((at, place));
                }
            }
        }
        let packed = pack(&mut others.into_iter().map(bits).collect::<Vec<_>>()).unwrap();
        let mut queries: Vec<Coarse> = hashes.into_iter().map(bits).collect();
        let mut found = Vec::new();
        collect_near(&mut queries, &packed, limit, &mut Vec::new(), |at, place| found.push((at, place))).unwrap();
        found.sort_unstable();
        assert!(expected.len() > 1000);
        assert_eq!(found, expected);
    }

    #[test]
    fn a_column_of_lists_is_profiled_by_the_lengths_of_its_texts() {
        let mut lists = ListBuilder::new(StringBuilder::new());
        lists.append_value([Some("a"), Some("abc")]);
        lists.append_value([None, Some("abc"), Some("abcdef")]);
        let column: ArrayRef = Arc::new(lists.finish());
        let mut profile = Profile::new("captions".to_string());
        profile.add(&texts_of(&column).unwrap(), &mut Vec::new()).unwrap();
        assert_eq!((profile.texts, profile.missing, profile.sum, profile.sum_of_squares), (4, 1, 13, 55));
        assert_eq!((profile.shortest, profile.longest, profile.distinct.texts.len()), (1, 6, 3));
        assert_eq!(profile.byte_counts[b'a' as usize..=b'f' as usize], [4, 3, 3, 1, 1, 1]);
        // As `data_unigram_floor.py` computed it with NumPy.
        assert!((unigram_entropy(&profile.byte_counts) - 1.631345420808597).abs() < 1e-12);
    }

    #[test]
    fn texts_of_one_hash_but_other_bytes_stay_apart() {
        let mut distinct = Distinct::default();
        for text in ["left", "right", "left", "right", "right"] {
            distinct.insert(7, text.as_bytes()).unwrap();
        }
        assert_eq!(distinct.texts.iter().map(|text| text.count).collect::<Vec<_>>(), [2, 3]);
        assert_eq!(distinct.first_by(|text| Reverse(text.count)), [1, 0]);
    }
}
