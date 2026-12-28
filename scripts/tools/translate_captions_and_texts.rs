//! Picks the English captions and the languages of listed rows, and writes them as tables of
//! requests for the translator, in the order in which training needs the rows. Turns the tables
//! the translator finished into the lists that `rewrite_bucket_shards write` reads, each text held
//! against its row in the shard.
//!
//! Spaces, words and letters are Python's, since a Python script picked the captions translated so
//! far. Unlike there, a clip whose captions are all too long is not left out.
//!
//! File: scripts/tools/translate_captions_and_texts.rs
//! Author: Ash Vardanian
//! Date: December 27, 2026

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::fs::{self, File};
use std::num::NonZeroUsize;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use anyhow::{Context, Result, ensure};
use arrow::array::{Array, ArrayRef, AsArray, FixedSizeBinaryArray, Int64Array, RecordBatch, StringArray};
use arrow::compute::cast;
use arrow::datatypes::{ArrowNativeType, DataType, Int64Type};
use clap::{Args, Parser, Subcommand};
use corpus_tools::library::row_keys_and_fingerprints::{Key, KeyForm, Keys};
use corpus_tools::library::{parquet_and_tar_shards, row_keys_and_fingerprints, worker_pools_and_footprint};
use forkunion as fu;
use parquet::arrow::ProjectionMask;
use parquet::arrow::arrow_reader::{ArrowReaderMetadata, ParquetRecordBatchReaderBuilder};
use regex::Regex;
use stringzilla as sz;
use unicode_properties::{GeneralCategoryGroup, UnicodeGeneralCategory};

const SEED: u64 = 20_261_227;
/// How many languages of the best translator a row ends with at least.
const LANGUAGES_IN_ROW: usize = 2;
/// Every language, with its weight in the draw.
const LANGUAGES: [(&str, f64); 34] = [
    ("bn", 2.0),
    ("fil", 2.0),
    ("mi", 2.0),
    ("no", 2.0),
    ("sw", 2.0),
    ("te", 2.0),
    ("th", 2.0),
    ("hi", 2.0),
    ("el", 2.0),
    ("ko", 2.0),
    ("uk", 2.0),
    ("fa", 2.0),
    ("ru", 2.0),
    ("ar", 2.0),
    ("he", 2.0),
    ("cs", 1.0),
    ("da", 1.0),
    ("de", 1.0),
    ("es", 1.0),
    ("fi", 1.0),
    ("fr", 1.0),
    ("hr", 1.0),
    ("hu", 1.0),
    ("id", 1.0),
    ("it", 1.0),
    ("ja", 1.0),
    ("nl", 1.0),
    ("pl", 1.0),
    ("pt", 1.0),
    ("ro", 1.0),
    ("sv", 1.0),
    ("tr", 1.0),
    ("vi", 1.0),
    ("zh", 1.0),
];
const BEST: &str = "translategemma27b_languages";
const OTHERS: [&str; 2] = ["translategemma12b_languages", "nllb3b_languages"];
/// Sets whose originals are in many languages, and sets whose originals describe no picture.
const MULTILINGUAL: [&str; 2] = ["wit", "datacomp-small"];
const NOT_CAPTIONS: [&str; 2] = ["fashion-iq", "doclaynet"];
/// The translator reads all it has written under a name before each table of that name.
const TABLES_IN_NAME: usize = 100;
/// The only translator whose texts are written back, and the start of the names of its columns.
const TRANSLATOR: (&str, &str) = ("translategemma-27b", "translategemma27b");
/// The starts of the names of the columns of every translator that a shard may hold.
const MODELS: [&str; 3] = ["translategemma27b", "translategemma12b", "nllb3b"];

/// In bytes; a longer text is cut and a shorter one is left out.
const LONGEST: usize = 200;
const SHORTEST: usize = 12;
const ENGLISH_WORDS: [&str; 26] = [
    "the", "a", "an", "of", "and", "with", "in", "on", "at", "is", "are", "to", "from", "for", "by", "its", "his",
    "her", "their", "this", "that", "near", "over", "under", "into", "two",
];
const CLAUSE_WORDS: [&str; 7] = ["while", "with", "against", "under", "near", "beside", "surrounded"];

/// Openings such as "This image shows".
const LEAD: &str = concat!(
    r"(?i)^(?:(?:this|the|an?) (?:[\w-]+ ){0,3}?(?:image|photo|photograph|picture|video|clip)s? ",
    r"(?:is (?:of|an? (?:[\w-]+ ){0,3}?(?:image|photo|photograph|picture|view|shot) of)|shows?|showing|depicts?|",
    r"depicting|features?|featuring|captures?|capturing|displays?|presents?|showcases?|of)",
    r"|this is an? (?:[\w-]+,? ){0,4}?(?:image|photo|photograph|picture|view|shot) of) ",
);
/// Addresses, file names and markup.
const NOISE: &str = r"(?i)https?:|www\.|\.(?:com|jpe?g|png|gif)\b|[#@_|<>{}\[\]\\]|\u{fffd}";
/// Words of moving, of direction and of order; two more have a condition on what follows.
const MOTION: &str = concat!(
    r"(?i)\b(?:",
    r"(?:walk|jump|turn|climb|crawl|crash|kick|pull|push|lift|lower|pour|roll|flip|bend|lean|reach|follow|approach|",
    r"enter|exit|return|fall|throw|toss|march|leap|swing|drift|sail|row|spray|spill|pass|land|pick|open|rais|",
    r"danc|slid|rotat|rid|driv|chas|arriv|leav|mov|dic|wav|shak|bounc|dodg|skat|smash|stack|unload|load|",
    r"collid|overtak|merg|swerv|accelerat|brak|revers|circl|spread|stir|whisk|unfold|fold|peel|twist|wip|sprint|",
    r"stumbl|tumbl|div|juggl|dribbl|catch|hit|zoom|tilt|rush|flee|escap|transition)(?:e?s|ed|d|ing|e)?",
    r"|pann(?:ed|ing)|(?:camera|it|shot|view) pans",
    r"|run(?:s|ning)?|ran|swim(?:s|ming)?|swam|spin(?:s|ning)?|spun|chop(?:s|ping|ped)?|drop(?:s|ping|ped)?",
    r"|grab(?:s|bing|bed)?|stop(?:s|ping|ped)?|step(?:s|ping|ped)?|flip(?:s|ping|ped)|hop(?:s|ping|ped)?",
    r"|cut(?:s|ting)?|put(?:s|ting)?|tak(?:es|ing)|took|fl(?:y|ies|ew|ying)|threw|caught|fell|rode|drove|slid|swung",
    r"|(?:sit|sat|stand|stood|get|got|lay|lie|bend|kneel)s?(?:ting|ing)? (?:up|down|out|off)",
    r"|towards?|away|forwards?|backwards?|upwards?|downwards?|sideways|across|into|onto|out of|through|past|",
    r"left to right|right to left|(?:to|from) the (?:left|right)|clockwise|around|along",
    r"|then|after|afterwards|before|until|begins?|starts?|started|finally|first|again|back and forth|",
    r"continues?|finish(?:es|ed)?|as (?:he|she|they|it|the)",
    r")\b",
);
const CLOSING: &str = r"(?i)\b(?:clos|plac)(?:es|ed|ing)\b";
const NEXT: &str = r"(?i)\bnext\b";

#[derive(Parser)]
#[command(about = "Writes the captions of listed rows as tables of requests for the translator")]
struct Arguments {
    #[command(subcommand)]
    verb: Verb,
}

#[derive(Subcommand)]
enum Verb {
    /// Writes the captions of listed rows as tables of requests for the translator.
    Request(RequestArguments),
    /// Turns the translator's finished tables into the lists of `rewrite_bucket_shards write`, and
    /// writes nothing to the store.
    WriteBack(WriteBackArguments),
}

#[derive(Args)]
struct RequestArguments {
    /// The rows: a Parquet file with the columns `shard`, `row`, `key` and `first_step`
    rows: PathBuf,
    /// Folder of the training sets
    #[arg(long)]
    root: PathBuf,
    #[arg(long)]
    output: PathBuf,
    /// Languages that stay with the translator they have, and are not drawn or counted
    #[arg(long, num_args = 1..)]
    without: Vec<String>,
    /// Requests in a table
    #[arg(long, default_value_t = 4096)]
    requests: usize,
}

#[derive(Args)]
struct WriteBackArguments {
    /// The translator's finished tables, or globs of them, as `ready/third/*/*.parquet`, with the
    /// columns `name`, `rows`, `row`, `key`, `language`, `text` and `translator`; the folder above
    /// a table's set names the part in the lists written
    #[arg(long, num_args = 1.., required = true)]
    tables: Vec<String>,
    /// A folder laid out like the bucket, such as its mount, which is only read
    #[arg(long)]
    root: PathBuf,
    /// Lists whose texts are left out of the write, by `shard` or else `name`, `row` and `language`
    #[arg(long, num_args = 1..)]
    leave_out: Vec<PathBuf>,
    /// Lists of requests taken out before they were translated; a text of the tables that one
    /// names is a fault, and nothing is written
    #[arg(long, num_args = 1..)]
    skipped: Vec<PathBuf>,
    /// Lists of texts to take out of the store, as `--leave-out`, with `text` and `part`
    #[arg(long, num_args = 1.., requires = "stored")]
    remove: Vec<PathBuf>,
    /// The parts of the translation that the store holds, as `first second`; only their texts in
    /// `--remove` are taken out
    #[arg(long, num_args = 1..)]
    stored: Vec<String>,
    /// Folder of the lists
    #[arg(long)]
    output: PathBuf,
    /// Workers, each on one shard at a time; by default every core the process may run on
    #[arg(long)]
    threads: Option<NonZeroUsize>,
}

struct Request {
    /// The first step that draws the row; the rows that none draws come last.
    step: i64,
    row: usize,
    key: [u8; 32],
    language: String,
    text: String,
}

#[derive(Default)]
struct Shard {
    name: String,
    rows: usize,
    requests: Vec<Request>,
    counts: BTreeMap<&'static str, usize>,
    /// Rows that get no translation, by the reason.
    unusable: BTreeMap<&'static str, usize>,
}

/// A listed row: the first step that draws it, and its key as the list holds it.
struct Listed {
    step: i64,
    key: (KeyForm, Vec<u8>),
}

/// The listed rows of a shard, by their place in it.
type ListedRows = HashMap<usize, Listed>;

/// What a worker keeps: the shards it read, the bytes it wrote, and what failed.
#[derive(Default)]
struct Worker {
    shards: Vec<Shard>,
    written: u64,
    failures: Vec<anyhow::Error>,
}

/// The translated texts of some rows of a shard, by row: each with its model, language and text.
type HeldTexts = HashMap<usize, Vec<(&'static str, String, String)>>;

/// A text of the translator's tables, and the table it is in.
struct Translation {
    table: usize,
    /// The rows of its shard when the text was requested.
    rows: usize,
    row: usize,
    key: (KeyForm, Vec<u8>),
    language: String,
    text: String,
}

/// A text that a list names, with the part of the translation it is in where the list says.
struct Named {
    shard: String,
    row: usize,
    language: String,
    text: String,
    part: String,
}

/// A line of a list that `rewrite_bucket_shards write` reads: a text, the row it stands in as that
/// row is named, and the model whose columns hold it. Its source is the table or list it comes
/// from.
struct Line {
    source: usize,
    shard: usize,
    row: usize,
    key: String,
    fingerprint: String,
    model: &'static str,
    language: String,
    text: String,
}

/// A text that no list gets, and why.
struct Refused {
    source: usize,
    shard: usize,
    row: usize,
    language: String,
    reason: String,
}

/// What a worker keeps of its shards: the texts to write and to remove, those refused, and what
/// failed.
#[derive(Default)]
struct WriteBackWorker {
    added: Vec<Line>,
    removed: Vec<Line>,
    refused_additions: Vec<Refused>,
    refused_removals: Vec<Refused>,
    failures: Vec<anyhow::Error>,
}

/// The patterns that judge a caption, built once in `main` and read by every worker.
struct Rules {
    lead: Regex,
    noise: Regex,
    motion: Regex,
    closing: Regex,
    next: Regex,
}

fn is_space(letter: char) -> bool {
    letter.is_whitespace() || ('\x1c'..='\x1f').contains(&letter)
}

fn is_letter(letter: char) -> bool {
    if letter.is_ascii() {
        letter.is_ascii_alphabetic()
    } else {
        letter.general_category_group() == GeneralCategoryGroup::Letter
    }
}

fn is_word(letter: char) -> bool {
    letter == '_' || is_letter(letter) || letter.is_numeric()
}

fn words(text: &str) -> impl Iterator<Item = &str> {
    text.split(is_space).filter(|word| !word.is_empty())
}

fn join_words(text: &str) -> String {
    words(text).collect::<Vec<_>>().join(" ")
}

fn fits(text: &str) -> bool {
    (SHORTEST..LONGEST).contains(&text.len()) && text.contains(' ')
}

/// Whether the text ends in an abbreviation of up to three letters, such as "Dr.".
fn ends_in_abbreviation(text: &str) -> bool {
    let Some(text) = text.strip_suffix('.') else { return false };
    let small = text.bytes().rev().take(2).take_while(u8::is_ascii_lowercase).count();
    let mut before = text[..text.len() - small].chars().rev();
    before.next().is_some_and(|letter| letter.is_ascii_uppercase()) && !before.next().is_some_and(is_word)
}

fn first_sentence(text: &str) -> &str {
    let mut before = None;
    for (at, letter) in text.char_indices() {
        let rest = &text[at..];
        let spaces = &rest[..rest.find(|letter| !is_space(letter)).unwrap_or(rest.len())];
        if spaces.contains('\n') {
            return &text[..at];
        }
        let is_ended = matches!(before, Some('.' | '!' | '?'))
            && (!spaces.is_empty() || rest.strip_prefix(['"', '\'']).is_some_and(|rest| rest.starts_with(is_space)));
        if is_ended && !ends_in_abbreviation(&text[..at]) {
            return &text[..at];
        }
        before = Some(letter);
    }
    text
}

/// The text up to the last clause that fits, or nothing.
fn cut_at_clause(text: &str) -> &str {
    let (mut at, mut end) = (0, 0);
    while at < LONGEST {
        let mut letters = text[at..].chars();
        let Some(letter) = letters.next() else { break };
        let rest = letters.as_str();
        let length = if matches!(letter, ',' | ';' | ':') && rest.starts_with(is_space) {
            letter.len_utf8() + rest.chars().next().unwrap().len_utf8()
        } else if is_space(letter)
            && let Some(following) = rest.strip_prefix(['-', '–', '—'])
            && following.starts_with(is_space)
        {
            letter.len_utf8() + rest.len() - following.len() + following.chars().next().unwrap().len_utf8()
        } else if is_space(letter)
            && CLAUSE_WORDS.iter().any(|word| rest.strip_prefix(word).is_some_and(|rest| rest.starts_with(is_space)))
        {
            letter.len_utf8()
        } else {
            at += letter.len_utf8();
            continue;
        };
        end = at;
        at += length;
    }
    &text[..end]
}

/// The English of a caption that joins several languages, each after its name, or the caption
/// itself; nothing if it names only others.
fn english_part(text: &str) -> Option<&str> {
    const NAME: &str = "English: ";
    for (at, _) in text.match_indices(NAME) {
        let part = &text[at + NAME.len()..];
        let Some(first) = part.chars().next() else { continue };
        if text[..at].chars().next_back().is_some_and(is_word) {
            continue;
        }
        let end = part[first.len_utf8()..].char_indices().map(|(end, letter)| (end + first.len_utf8(), letter)).find(
            |&(end, letter)| {
                let rest = &part[end..];
                let name = &rest[letter.len_utf8()..];
                rest == "\n" || is_space(letter) && starts_with_name(name)
            },
        );
        return Some(end.map_or(part, |(end, _)| &part[..end]));
    }
    (!starts_with_name(text)).then_some(text)
}

/// Whether the text starts with a word, a colon and a space.
fn starts_with_name(text: &str) -> bool {
    let rest = text.trim_start_matches(is_word);
    rest.len() < text.len() && rest.starts_with(": ")
}

/// Sentence case for a text in capitals.
fn lower_capitals(text: String) -> String {
    if !text.chars().any(char::is_uppercase) || text.chars().any(char::is_lowercase) {
        return text;
    }
    let mut letters = text.chars();
    let first = letters.next().into_iter().flat_map(char::to_uppercase);
    first.chain(letters.as_str().to_lowercase().chars()).collect()
}

impl Rules {
    fn new() -> Result<Self> {
        Ok(Self {
            lead: Regex::new(LEAD)?,
            noise: Regex::new(NOISE)?,
            motion: Regex::new(MOTION)?,
            closing: Regex::new(CLOSING)?,
            next: Regex::new(NEXT)?,
        })
    }

    fn speaks_of_motion(&self, text: &str) -> bool {
        self.motion.is_match(text)
            || self.closing.find_iter(text).any(|found| !text[found.end()..].starts_with('-'))
            || self.next.find_iter(text).any(|found| {
                !text[found.end()..].get(..3).is_some_and(|following| following.eq_ignore_ascii_case(" to"))
            })
    }

    /// Whether a caption is usable English; one of a multilingual set must also hold two function
    /// words.
    fn is_english(&self, text: &str, is_multilingual: bool) -> bool {
        let (mut characters, mut letters, mut plain) = (0, 0, 0);
        for letter in text.chars() {
            characters += 1;
            if is_letter(letter) {
                letters += 1;
                plain += usize::from(letter.is_ascii());
            }
        }
        if (plain as f64) / (letters.max(1) as f64) < 0.95
            || (letters as f64) < 0.6 * characters as f64
            || self.noise.is_match(text)
        {
            return false;
        }
        let text = text.to_lowercase();
        !is_multilingual || words(&text).filter(|word| ENGLISH_WORDS.contains(word)).collect::<HashSet<_>>().len() >= 2
    }

    /// The first sentence of a description without its "This image shows", cut if it is long.
    fn shorten(&self, description: &str) -> Option<String> {
        let text = first_sentence(description.trim_matches(is_space));
        let mut rest = match self.lead.find(text) {
            Some(lead) => &text[lead.end()..],
            None => text,
        };
        if rest.len() == text.len()
            && let Some((lead, following)) = text.split_at_checked("this is ".len())
            && lead.eq_ignore_ascii_case("this is ")
            && ["a ", "an ", "the "]
                .iter()
                .any(|article| following.get(..article.len()).is_some_and(|start| start.eq_ignore_ascii_case(article)))
        {
            rest = following;
        }
        let text = join_words(rest);
        let mut text = text.trim_matches(['"', '\'', '*', ' ']);
        if text.len() >= LONGEST {
            text = cut_at_clause(text);
        }
        if text.len() < SHORTEST || !text.contains(' ') {
            return None;
        }
        let mut letters = text.chars();
        let first = letters.next()?;
        Some(first.to_uppercase().chain(letters.as_str().chars()).collect())
    }

    /// The short English originals of a picture, or without them the start of its first
    /// description that has one.
    fn picture_texts(&self, originals: &[&str], descriptions: &[&str], is_multilingual: bool) -> Vec<String> {
        let texts: Vec<_> = originals
            .iter()
            .filter(|text| !text.is_empty())
            .filter_map(|text| if is_multilingual { english_part(text) } else { Some(text) })
            .filter(|text| self.is_english(text, is_multilingual))
            .map(join_words)
            .filter(|text| fits(text))
            .collect();
        let described =
            || descriptions.iter().filter_map(|text| self.shorten(text)).find(|text| self.is_english(text, false));
        let texts = if texts.is_empty() { described().into_iter().collect() } else { texts };
        texts.into_iter().map(lower_capitals).collect()
    }

    /// The short English captions of a clip, each once, or without them the start of its first long
    /// caption that has one.
    fn clip_texts(&self, captions: &[&str]) -> Vec<String> {
        let mut known = HashSet::new();
        let texts: Vec<_> = captions
            .iter()
            .map(|text| text.trim_matches(is_space))
            .filter(|text| fits(text) && self.is_english(text, false))
            .map(join_words)
            .filter(|text| known.insert(text.clone()))
            .collect();
        let long = captions.iter().filter(|text| text.len() >= LONGEST);
        let start = || long.filter_map(|text| self.shorten(text)).find(|text| self.is_english(text, false));
        let texts = if texts.is_empty() { start().into_iter().collect() } else { texts };
        texts.into_iter().map(lower_capitals).collect()
    }

    /// Why none of a row's captions is usable, judged by the first.
    fn why_unusable(&self, captions: &[&str], is_multilingual: bool) -> &'static str {
        let Some(caption) = captions.iter().find(|text| !text.is_empty()) else { return "no English caption" };
        let english = if is_multilingual { english_part(caption) } else { Some(*caption) };
        match english {
            Some(text) if self.noise.is_match(text) => "an address, a file name or markup",
            Some(text) if self.is_english(text, is_multilingual) && text.len() >= LONGEST => "too long",
            Some(text) if self.is_english(text, is_multilingual) => "too short",
            _ => "not English",
        }
    }
}

/// The batches of a file with those of the columns that it has.
fn read(path: &Path, columns: &[&str]) -> Result<Vec<RecordBatch>> {
    let builder = ParquetRecordBatchReaderBuilder::try_new(File::open(path)?)?;
    let schema = builder.schema().clone();
    let roots = (0..schema.fields().len()).filter(|&at| columns.contains(&schema.field(at).name().as_str()));
    let mask = ProjectionMask::roots(builder.parquet_schema(), roots);
    Ok(builder.with_projection(mask).build()?.collect::<Result<_, _>>()?)
}

fn column(batch: &RecordBatch, name: &str, kind: &DataType) -> Result<Option<ArrayRef>> {
    batch.column_by_name(name).map(|column| cast(column, kind).with_context(|| name.to_string())).transpose()
}

/// The keys of a batch, as text or as digests.
fn keys_of(batch: &RecordBatch) -> Result<Keys> {
    let mut keys = Keys::default();
    keys.extend(batch.column_by_name("key").context("no column key")?)?;
    Ok(keys)
}

fn read_list(path: &Path) -> Result<BTreeMap<String, ListedRows>> {
    let mut listed = BTreeMap::<String, ListedRows>::new();
    for batch in read(path, &["shard", "row", "key", "first_step"])? {
        let required = |name: &str, kind| column(&batch, name, &kind)?.with_context(|| format!("no column {name}"));
        let (shards, rows) = (required("shard", DataType::Utf8)?, required("row", DataType::Int64)?);
        let (keys, steps) = (keys_of(&batch)?, required("first_step", DataType::Int64)?);
        for at in 0..batch.num_rows() {
            let step = if steps.is_valid(at) { steps.as_primitive::<Int64Type>().value(at) } else { i64::MAX };
            let shard = shards.as_string::<i32>().value(at);
            ensure!(!shard.contains("/test/"), "{shard} is a test");
            let (row, key) = (usize::try_from(rows.as_primitive::<Int64Type>().value(at))?, keys.get(at));
            let first = listed.entry(shard.to_string()).or_default().entry(row);
            let first = first.or_insert_with(|| Listed { step, key: key.owned() });
            let is_same = (first.key.0, first.key.1.as_slice()) == (key.form, key.bytes);
            ensure!(is_same, "{shard} lists row {row} with two keys");
            first.step = step.min(first.step);
        }
    }
    Ok(listed)
}

/// Languages that the row lacks, drawn by weight from its key alone.
fn draw(key: &[u8], count: usize, is_taken: impl Fn(&str) -> bool) -> Vec<&'static str> {
    let seed = sz::hash_with_seed(key, SEED);
    let mut ranked: Vec<_> = LANGUAGES
        .iter()
        .filter(|(language, _)| !is_taken(language))
        .map(|&(language, weight)| {
            let uniform = (sz::hash_with_seed(language, seed) as f64 + 1.0) / (u64::MAX as f64 + 2.0);
            (-uniform.ln() / weight, language)
        })
        .collect();
    ranked.sort_by(|one, other| one.0.total_cmp(&other.0));
    ranked.into_iter().take(count).map(|(_, language)| language).collect()
}

/// The languages to request for a row: those of the other translators, then new ones up to the
/// least number.
fn missing_languages(key: &[u8], best: &[&str], others: &[&str], without: &[String]) -> Vec<String> {
    let is_kept = |language: &str| without.iter().any(|kept| kept == language);
    let mut missing: Vec<String> = Vec::new();
    for language in others {
        if !is_kept(language) && !best.contains(language) && !missing.iter().any(|known| known == language) {
            missing.push(language.to_string());
        }
    }
    let held = best.iter().filter(|language| !is_kept(language)).count() + missing.len();
    let drawn = draw(key, LANGUAGES_IN_ROW.saturating_sub(held), |language| {
        is_kept(language) || best.contains(&language) || missing.iter().any(|known| known == language)
    });
    missing.extend(drawn.into_iter().map(str::to_string));
    missing
}

fn strings(lists: &Option<ArrayRef>, row: usize) -> Vec<&str> {
    let Some(lists) = lists.as_ref().filter(|lists| lists.is_valid(row)) else { return Vec::new() };
    let lists = lists.as_list::<i32>();
    let values = lists.values().as_string::<i32>();
    let offsets = lists.value_offsets();
    (offsets[row].as_usize()..offsets[row + 1].as_usize())
        .filter(|&at| values.is_valid(at))
        .map(|at| values.value(at))
        .collect()
}

/// The captions of a row that are worth translating, in an order drawn from its key; those of a
/// clip that speak of motion come first.
fn row_texts(rules: &Rules, key: &[u8], set: &str, captions: [&[&str]; 4], is_clip: bool) -> Vec<String> {
    let [clip, originals, descriptions, more_descriptions] = captions;
    let mut texts = if is_clip {
        rules.clip_texts(clip)
    } else {
        let originals = if NOT_CAPTIONS.contains(&set) { &[] } else { originals };
        let descriptions: Vec<_> =
            [descriptions, more_descriptions].iter().filter_map(|texts| texts.first().copied()).collect();
        rules.picture_texts(originals, &descriptions, MULTILINGUAL.contains(&set))
    };
    let seed = sz::hash_with_seed(key, SEED);
    texts.sort_by_cached_key(|text| (is_clip && !rules.speaks_of_motion(text), sz::hash_with_seed(text, seed)));
    texts
}

fn read_shard(root: &Path, name: &str, listed: &ListedRows, without: &[String], rules: &Rules) -> Result<Shard> {
    const CAPTIONS: [&str; 4] =
        ["captions", "original_caption_english", "qwen3vl8b_caption_english", "qwen35_caption_english"];
    let path = root.join(name);
    let set = name.split('/').next().unwrap();
    let columns: Vec<_> = ["key", BEST].into_iter().chain(OTHERS).chain(CAPTIONS).collect();
    let batches = parquet_and_tar_shards::retry(&path, || read(&path, &columns))?;
    let mut shard = Shard { name: name.to_string(), ..Shard::default() };
    for batch in batches {
        let lists = DataType::new_list(DataType::Utf8, true);
        let keys = keys_of(&batch)?;
        let [best, second, third] = [BEST, OTHERS[0], OTHERS[1]].map(|name| column(&batch, name, &lists));
        let (best, second, third) = (best?, second?, third?);
        let captions = CAPTIONS.map(|name| column(&batch, name, &lists));
        let captions = captions.into_iter().collect::<Result<Vec<_>>>()?;
        for at in 0..batch.num_rows() {
            let (row, key) = (shard.rows + at, keys.get(at));
            let Some(listed) = listed.get(&row) else { continue };
            if (key.form, key.bytes) != (listed.key.0, listed.key.1.as_slice()) {
                *shard.counts.entry("rows whose key differs from the list's").or_default() += 1;
                continue;
            }
            let digest = <[u8; 32]>::try_from(key.bytes).ok().filter(|_| key.form == KeyForm::Digest);
            let key = digest.with_context(|| format!("row {row} of {name} has the key {key}, not 32 bytes"))?;
            let others = [strings(&second, at), strings(&third, at)].concat();
            let best = strings(&best, at);
            let languages = missing_languages(&key, &best, &others, without);
            if languages.is_empty() {
                *shard.counts.entry("rows that lack nothing").or_default() += 1;
                continue;
            }
            let captions: Vec<_> = captions.iter().map(|lists| strings(lists, at)).collect();
            let texts = row_texts(
                rules,
                &key,
                set,
                [&captions[0], &captions[1], &captions[2], &captions[3]],
                batch.column_by_name("captions").is_some(),
            );
            if texts.is_empty() {
                *shard.counts.entry("rows without a usable caption").or_default() += 1;
                let captions = captions.concat();
                *shard.unusable.entry(rules.why_unusable(&captions, MULTILINGUAL.contains(&set))).or_default() += 1;
                continue;
            }
            *shard.counts.entry("rows to translate").or_default() += 1;
            for (language, text) in languages.into_iter().zip(texts.iter().cycle()) {
                let kind = if others.contains(&language.as_str()) {
                    "requests in place of another translator"
                } else {
                    "requests in a new language"
                };
                *shard.counts.entry(kind).or_default() += 1;
                shard.requests.push(Request { step: listed.step, row, key, language, text: text.clone() });
            }
        }
        shard.rows += batch.num_rows();
    }
    *shard.counts.entry("rows not found").or_default() += listed.keys().filter(|&&row| row >= shard.rows).count();
    Ok(shard)
}

/// Writes a table in the translator's own form: `name`, `rows`, `row`, `key`, `language`, `text`.
fn write_table(path: &Path, requests: &[(&Shard, &Request)]) -> Result<u64> {
    let texts = |text: fn(&(&Shard, &Request)) -> String| {
        Arc::new(StringArray::from_iter_values(requests.iter().map(text))) as ArrayRef
    };
    let numbers = |number: fn(&(&Shard, &Request)) -> usize| -> Result<ArrayRef> {
        let numbers = requests.iter().map(|request| i64::try_from(number(request))).collect::<Result<Vec<_>, _>>()?;
        Ok(Arc::new(Int64Array::from(numbers)))
    };
    let keys = FixedSizeBinaryArray::try_from_iter(requests.iter().map(|(_, request)| request.key))?;
    let batch = RecordBatch::try_from_iter_with_nullable([
        ("name", texts(|(shard, _)| shard.name.clone()), false),
        ("rows", numbers(|(shard, _)| shard.rows)?, false),
        ("row", numbers(|(_, request)| request.row)?, false),
        ("key", Arc::new(keys) as ArrayRef, false),
        ("language", texts(|(_, request)| request.language.clone()), false),
        ("text", texts(|(_, request)| request.text.clone()), false),
    ])?;
    fs::create_dir_all(path.parent().context("no folder")?)?;
    let mut writer = parquet_and_tar_shards::writer(File::create_new(path)?, batch.schema(), requests.len())?;
    writer.write(&batch)?;
    writer.close()?;
    Ok(fs::metadata(path)?.len())
}

/// The first failure of any worker, if one failed.
fn first_failure(workers: &mut [Worker]) -> Result<()> {
    workers.iter_mut().flat_map(|worker| worker.failures.drain(..)).next().map_or(Ok(()), Err)
}

fn request(arguments: &RequestArguments, rules: &Rules) -> Result<()> {
    let start = Instant::now();
    let listed: Vec<_> = read_list(&arguments.rows)?.into_iter().collect();
    println!("{} rows listed in {} shards", listed.iter().map(|(_, rows)| rows.len()).sum::<usize>(), listed.len());
    let mut pool = worker_pools_and_footprint::spawn(None)?;
    let mut workers: Vec<Worker> = (0..pool.threads_count()).map(|_| Worker::default()).collect();
    let shards = fu::ParallelRange::new(0..listed.len());
    fu::fold_with_scratch(&mut pool, shards, fu::DynamicScheduler, &mut workers, |worker, at, _, _| {
        let (name, rows) = &listed[at];
        match read_shard(&arguments.root, name, rows, &arguments.without, rules) {
            Ok(shard) => worker.shards.push(shard),
            Err(error) => worker.failures.push(error.context(name.clone())),
        }
    })?;
    first_failure(&mut workers)?;
    let mut shards: Vec<Shard> = workers.iter_mut().flat_map(|worker| worker.shards.drain(..)).collect();
    shards.sort_unstable_by(|one, other| one.name.cmp(&other.name));
    let mut counts = BTreeMap::new();
    for (kind, count) in shards.iter().flat_map(|shard| &shard.counts) {
        *counts.entry(*kind).or_insert(0) += count;
    }
    counts.iter().for_each(|(kind, count)| println!("{count} {kind}"));
    let mut unusable = BTreeMap::new();
    for shard in &shards {
        let set = shard.name.split('/').next().unwrap();
        for (reason, count) in &shard.unusable {
            *unusable.entry((set, *reason)).or_insert(0) += count;
        }
    }
    unusable.iter().for_each(|((set, reason), count)| println!("no translation\t{set}\t{reason}\t{count}"));
    let mut requests: Vec<_> =
        shards.iter().flat_map(|shard| shard.requests.iter().map(move |request| (shard, request))).collect();
    requests.sort_by_key(|(_, request)| request.step);
    let tables: Vec<_> = requests.chunks(arguments.requests).collect();
    let numbers = fu::ParallelRange::new(0..tables.len());
    fu::fold_with_scratch(&mut pool, numbers, fu::DynamicScheduler, &mut workers, |worker, table, _, _| {
        let name = format!("{table:05}/captions-{:02}.parquet", table / TABLES_IN_NAME);
        match write_table(&arguments.output.join(&name), tables[table]) {
            Ok(bytes) => worker.written += bytes,
            Err(error) => worker.failures.push(error.context(name)),
        }
    })?;
    first_failure(&mut workers)?;
    let bytes: u64 = workers.iter().map(|worker| worker.written).sum();
    println!(
        "{} requests in {} tables, {bytes} bytes, {:.0} s, peak memory {}",
        requests.len(),
        tables.len(),
        start.elapsed().as_secs_f64(),
        worker_pools_and_footprint::peak_memory()?
    );
    Ok(())
}

/// The shard of a table or a list, in `v4` where it still names `v1`.
fn shard_of(name: &str) -> String {
    name.replacen("/v1/", "/v4/", 1)
}

/// The column that names the shard of each row: `shard`, or else `name`.
fn shard_column(batch: &RecordBatch) -> Result<ArrayRef> {
    let name = if batch.column_by_name("shard").is_some() { "shard" } else { "name" };
    column(batch, name, &DataType::Utf8)?.context("no column shard or name")
}

/// The texts of a list, with `text` and `part` where it has them.
fn read_named(path: &Path) -> Result<Vec<Named>> {
    let mut named = Vec::new();
    for batch in read(path, &["shard", "name", "row", "language", "text", "part"])? {
        let required = |name: &str, kind| column(&batch, name, &kind)?.with_context(|| format!("no column {name}"));
        let (shards, rows) = (shard_column(&batch)?, required("row", DataType::Int64)?);
        let languages = required("language", DataType::Utf8)?;
        let [texts, parts] = ["text", "part"].map(|name| column(&batch, name, &DataType::Utf8));
        let (texts, parts) = (texts?, parts?);
        let value = |column: &Option<ArrayRef>, at: usize| {
            column.as_ref().map_or("", |column| column.as_string::<i32>().value(at)).to_string()
        };
        for at in 0..batch.num_rows() {
            named.push(Named {
                shard: shard_of(shards.as_string::<i32>().value(at)),
                row: usize::try_from(rows.as_primitive::<Int64Type>().value(at))?,
                language: languages.as_string::<i32>().value(at).to_string(),
                text: value(&texts, at),
                part: value(&parts, at),
            });
        }
    }
    Ok(named)
}

/// The texts of the translator's tables, by shard; a text of another translator refuses its table.
fn read_tables(tables: &[PathBuf]) -> Result<BTreeMap<String, Vec<Translation>>> {
    let mut shards = BTreeMap::<String, Vec<Translation>>::new();
    for (table, path) in tables.iter().enumerate() {
        for batch in read(path, &["shard", "name", "rows", "row", "key", "language", "text", "translator"])? {
            let required = |name: &str, kind| column(&batch, name, &kind)?.with_context(|| format!("no column {name}"));
            let (names, keys) = (shard_column(&batch)?, keys_of(&batch)?);
            let (counts, rows) = (required("rows", DataType::Int64)?, required("row", DataType::Int64)?);
            let [languages, texts, translators] =
                ["language", "text", "translator"].map(|name| required(name, DataType::Utf8));
            let (languages, texts, translators) = (languages?, texts?, translators?);
            for at in 0..batch.num_rows() {
                let translator = translators.as_string::<i32>().value(at);
                ensure!(
                    translator == TRANSLATOR.0,
                    "{} holds texts of {translator}, not of {}",
                    path.display(),
                    TRANSLATOR.0
                );
                let translation = Translation {
                    table,
                    rows: usize::try_from(counts.as_primitive::<Int64Type>().value(at))?,
                    row: usize::try_from(rows.as_primitive::<Int64Type>().value(at))?,
                    key: keys.get(at).owned(),
                    language: languages.as_string::<i32>().value(at).to_string(),
                    text: texts.as_string::<i32>().value(at).to_string(),
                };
                shards.entry(shard_of(names.as_string::<i32>().value(at))).or_default().push(translation);
            }
        }
    }
    Ok(shards)
}

/// The translated texts that the shard holds in these rows, each with the model whose columns hold
/// it.
fn held_texts(
    open: &impl Fn() -> Result<ParquetRecordBatchReaderBuilder<File>>,
    footer: &ArrowReaderMetadata,
    rows: &BTreeSet<usize>,
) -> Result<HeldTexts> {
    let schema = footer.schema();
    let models: Vec<_> =
        MODELS.into_iter().filter(|model| schema.index_of(&format!("{model}_captions")).is_ok()).collect();
    let roots = models.iter().flat_map(|model| [format!("{model}_captions"), format!("{model}_languages")]);
    let roots = roots.map(|name| schema.index_of(&name)).collect::<Result<Vec<_>, _>>()?;
    let mask = ProjectionMask::roots(footer.parquet_schema(), roots);
    let (mut held, mut first) = (HashMap::<usize, Vec<_>>::new(), 0);
    for (group, metadata) in footer.metadata().row_groups().iter().enumerate() {
        let end = first + usize::try_from(metadata.num_rows())?;
        if rows.range(first..end).next().is_some() {
            let reader = open()?.with_projection(mask.clone()).with_row_groups(vec![group]);
            let mut start = first;
            for batch in reader.with_batch_size((end - first).max(1)).build()? {
                let batch = batch?;
                for &row in rows.range(start..start + batch.num_rows()) {
                    for model in &models {
                        let lists = |kind: &str| batch.column_by_name(&format!("{model}_{kind}")).cloned();
                        let (texts, languages) = (lists("captions"), lists("languages"));
                        let pairs = strings(&languages, row - start).into_iter().zip(strings(&texts, row - start));
                        let pairs = pairs.map(|(language, text)| (*model, language.to_string(), text.to_string()));
                        held.entry(row).or_default().extend(pairs);
                    }
                }
                start += batch.num_rows();
            }
        }
        first = end;
    }
    Ok(held)
}

/// Holds the texts of one shard against its rows. A new text needs the row's key and the shard's
/// count of rows, and a text to remove needs to stand in its row; each gets the row's fingerprint.
fn check_shard(
    root: &Path,
    shard: usize,
    name: &str,
    translations: &[Translation],
    removals: &[(usize, &Named)],
    worker: &mut WriteBackWorker,
) -> Result<()> {
    let path = root.join(name);
    let footer = parquet_and_tar_shards::retry(&path, || {
        Ok(ArrowReaderMetadata::load(&File::open(&path)?, Default::default())?)
    })?;
    let open =
        || -> Result<_> { Ok(ParquetRecordBatchReaderBuilder::new_with_metadata(File::open(&path)?, footer.clone())) };
    let count = usize::try_from(footer.metadata().file_metadata().num_rows())?;
    let wanted =
        translations.iter().map(|translation| translation.row).chain(removals.iter().map(|(_, named)| named.row));
    let rows: Vec<usize> = wanted.filter(|&row| row < count).collect::<BTreeSet<_>>().into_iter().collect();
    let row_names =
        parquet_and_tar_shards::retry(&path, || row_keys_and_fingerprints::fingerprint_rows_of(open()?, &rows))?;
    for translation in translations {
        let key = Key { form: translation.key.0, bytes: &translation.key.1 }.to_string();
        let reason = match row_names.get(&translation.row).filter(|_| translation.rows == count) {
            None => format!("the shard has {count} rows, and the table {}", translation.rows),
            Some(found) if found.key != key => format!("the row has the key {}, and the table {key}", found.key),
            Some(found) => {
                worker.added.push(Line {
                    source: translation.table,
                    shard,
                    row: translation.row,
                    key,
                    fingerprint: found.fingerprint.clone(),
                    model: TRANSLATOR.1,
                    language: translation.language.clone(),
                    text: translation.text.clone(),
                });
                continue;
            }
        };
        let (row, language) = (translation.row, translation.language.clone());
        worker.refused_additions.push(Refused { source: translation.table, shard, row, language, reason });
    }
    if removals.is_empty() {
        return Ok(());
    }
    let removed_rows = removals.iter().map(|(_, named)| named.row).filter(|&row| row < count).collect();
    let held = parquet_and_tar_shards::retry(&path, || held_texts(&open, &footer, &removed_rows))?;
    for &(list, named) in removals {
        let mut texts = held.get(&named.row).into_iter().flatten();
        let model = texts.find(|(_, language, text)| *language == named.language && *text == named.text);
        let (row, language) = (named.row, named.language.clone());
        let Some((found, &(model, ..))) = row_names.get(&row).zip(model) else {
            let reason = "the row holds no such text in that language".into();
            worker.refused_removals.push(Refused { source: list, shard, row, language, reason });
            continue;
        };
        let (key, fingerprint, text) = (found.key.clone(), found.fingerprint.clone(), named.text.clone());
        worker.removed.push(Line { source: list, shard, row, key, fingerprint, model, language, text });
    }
    Ok(())
}

/// Writes the new texts as `rewrite_bucket_shards write --new-captions` reads them.
fn write_new_captions(path: &Path, shard_names: &[&str], lines: &[Line]) -> Result<()> {
    let texts = |text: fn(&Line) -> &str| Arc::new(StringArray::from_iter_values(lines.iter().map(text))) as ArrayRef;
    let rows = lines.iter().map(|line| i64::try_from(line.row)).collect::<Result<Vec<_>, _>>()?;
    let batch = RecordBatch::try_from_iter([
        (
            "shard",
            Arc::new(StringArray::from_iter_values(lines.iter().map(|line| shard_names[line.shard]))) as ArrayRef,
        ),
        ("row", Arc::new(Int64Array::from(rows))),
        ("key", texts(|line| &line.key)),
        ("row_sha256", texts(|line| &line.fingerprint)),
        ("model", texts(|line| line.model)),
        ("language", texts(|line| &line.language)),
        ("text", texts(|line| &line.text)),
    ])?;
    let mut writer = parquet_and_tar_shards::writer(File::create(path)?, batch.schema(), lines.len().max(1))?;
    writer.write(&batch)?;
    writer.close()?;
    Ok(())
}

/// Writes the texts to remove as `rewrite_bucket_shards write --captions` reads them:
/// tab-separated, under a header.
fn write_removals(path: &Path, shard_names: &[&str], lines: &[Line]) -> Result<()> {
    let mut text = String::new();
    row_keys_and_fingerprints::write_line(&["shard", "row", "row_sha256", "model", "language", "text"], &mut text);
    for line in lines {
        let row = line.row.to_string();
        let fields = [shard_names[line.shard], &row, &line.fingerprint, line.model, &line.language, &line.text];
        row_keys_and_fingerprints::write_line(&fields, &mut text);
    }
    Ok(fs::write(path, text)?)
}

fn write_refused(path: &Path, sources: &[&Path], shard_names: &[&str], refused: &[Refused]) -> Result<()> {
    let mut text = String::new();
    row_keys_and_fingerprints::write_line(&["source", "shard", "row", "language", "reason"], &mut text);
    for refused in refused {
        let (source, row) = (sources[refused.source].display().to_string(), refused.row.to_string());
        row_keys_and_fingerprints::write_line(
            &[&source, shard_names[refused.shard], &row, &refused.language, &refused.reason],
            &mut text,
        );
    }
    Ok(fs::write(path, text)?)
}

/// How many lines each of the tables or lists gave.
fn counts_by_source(sources: impl Iterator<Item = usize>, length: usize) -> Vec<usize> {
    let mut counts = vec![0; length];
    for source in sources {
        counts[source] += 1;
    }
    counts
}

fn write_back(arguments: &WriteBackArguments) -> Result<()> {
    let start = Instant::now();
    let mut tables = Vec::new();
    for pattern in &arguments.tables {
        let before = tables.len();
        for path in glob::glob(pattern)? {
            tables.push(path?);
        }
        ensure!(tables.len() > before, "no table matches {pattern}");
    }
    tables.sort_unstable();
    tables.dedup();
    let part_of = |table: &PathBuf| table.parent()?.parent()?.file_name()?.to_str().map(str::to_string);
    let parts: BTreeSet<String> = tables.iter().map(part_of).collect::<Option<_>>().context("a table is in no part")?;
    ensure!(parts.len() == 1, "the tables are of the parts {parts:?}");
    let part = parts.first().unwrap();

    let mut lists: Vec<&Path> = Vec::new();
    for list in arguments.leave_out.iter().chain(&arguments.remove) {
        if !lists.contains(&list.as_path()) {
            lists.push(list);
        }
    }
    let read_lists = |paths: &[&Path]| -> Result<Vec<Vec<Named>>> {
        paths.iter().map(|path| read_named(path).with_context(|| path.display().to_string())).collect()
    };
    let named = read_lists(&lists)?;
    let skipped_paths: Vec<&Path> = arguments.skipped.iter().map(PathBuf::as_path).collect();
    let skipped = read_lists(&skipped_paths)?;
    let places = |texts: &[Named]| -> HashSet<(String, usize, String)> {
        texts.iter().map(|text| (text.shard.clone(), text.row, text.language.clone())).collect()
    };
    let is_left_out = |list: usize| arguments.leave_out.iter().any(|path| path == lists[list]);
    let left_out: Vec<_> = named
        .iter()
        .enumerate()
        .map(|(list, texts)| if is_left_out(list) { places(texts) } else { HashSet::new() })
        .collect();
    let skipped: Vec<_> = skipped.iter().map(|texts| places(texts)).collect();

    let (mut read_counts, mut left_counts) = (vec![0usize; tables.len()], vec![0usize; tables.len()]);
    let (mut matched, mut dropped, mut faults) = (vec![0usize; lists.len()], vec![0usize; lists.len()], 0);
    let mut kept = BTreeMap::<String, Vec<Translation>>::new();
    for (shard, translations) in read_tables(&tables)? {
        let mut keeping = Vec::with_capacity(translations.len());
        for translation in translations {
            read_counts[translation.table] += 1;
            let place = (shard.clone(), translation.row, translation.language.clone());
            for (list, _) in skipped.iter().enumerate().filter(|(_, places)| places.contains(&place)) {
                let (table, row, language) = (tables[translation.table].display(), place.1, &place.2);
                eprintln!(
                    "fault	{table}	row {row} of {shard} in {language}	named by {}",
                    skipped_paths[list].display()
                );
                faults += 1;
            }
            let matching: Vec<_> = (0..lists.len()).filter(|&list| left_out[list].contains(&place)).collect();
            matching.iter().for_each(|&list| matched[list] += 1);
            if let Some(&list) = matching.first() {
                dropped[list] += 1;
                left_counts[translation.table] += 1;
            } else {
                keeping.push(translation);
            }
        }
        let twice =
            keeping.windows(2).find(|pair| (pair[0].row, &pair[0].language) == (pair[1].row, &pair[1].language));
        ensure!(
            twice.is_none(),
            "row {} of {shard} has two texts in one language",
            twice.map_or(0, |pair| pair[0].row)
        );
        kept.insert(shard, keeping);
    }
    ensure!(faults == 0, "{faults} texts of the tables were taken out before they were translated");

    let mut removals = BTreeMap::<&str, Vec<(usize, &Named)>>::new();
    let mut seen = HashSet::new();
    for (list, texts) in
        named.iter().enumerate().filter(|(list, _)| arguments.remove.iter().any(|path| path == lists[*list]))
    {
        for listed in texts.iter().filter(|listed| arguments.stored.contains(&listed.part)) {
            if seen.insert((&listed.shard, listed.row, &listed.language, &listed.text)) {
                removals.entry(&listed.shard).or_default().push((list, listed));
            }
        }
    }
    let shard_names: Vec<&str> =
        kept.keys().map(String::as_str).chain(removals.keys().copied()).collect::<BTreeSet<_>>().into_iter().collect();
    let mut pool = worker_pools_and_footprint::spawn(arguments.threads)?;
    let mut workers: Vec<WriteBackWorker> = (0..pool.threads_count()).map(|_| WriteBackWorker::default()).collect();
    let shards = fu::ParallelRange::new(0..shard_names.len());
    fu::fold_with_scratch(&mut pool, shards, fu::DynamicScheduler, &mut workers, |worker, shard, _, _| {
        let name = shard_names[shard];
        let translations = kept.get(name).map_or(&[][..], Vec::as_slice);
        let removed = removals.get(name).map_or(&[][..], Vec::as_slice);
        if let Err(error) = check_shard(&arguments.root, shard, name, translations, removed, worker) {
            worker.failures.push(error.context(name.to_string()));
        }
    })?;
    if let Some(error) = workers.iter_mut().flat_map(|worker| worker.failures.drain(..)).next() {
        return Err(error);
    }
    let order =
        |one: &Line, other: &Line| (one.shard, one.row, &one.language).cmp(&(other.shard, other.row, &other.language));
    let mut added: Vec<Line> = workers.iter_mut().flat_map(|worker| worker.added.drain(..)).collect();
    let mut removed: Vec<Line> = workers.iter_mut().flat_map(|worker| worker.removed.drain(..)).collect();
    added.sort_unstable_by(order);
    removed.sort_unstable_by(order);
    let refused_additions: Vec<Refused> =
        workers.iter_mut().flat_map(|worker| worker.refused_additions.drain(..)).collect();
    let refused_removals: Vec<Refused> =
        workers.iter_mut().flat_map(|worker| worker.refused_removals.drain(..)).collect();

    fs::create_dir_all(&arguments.output)?;
    let new_captions = arguments.output.join(format!("new-captions-{part}.parquet"));
    write_new_captions(&new_captions, &shard_names, &added)?;
    let table_paths: Vec<&Path> = tables.iter().map(PathBuf::as_path).collect();
    write_refused(&new_captions.with_extension("refused.tsv"), &table_paths, &shard_names, &refused_additions)?;
    let removals_path = arguments.output.join(format!("remove-{part}.tsv"));
    if !arguments.remove.is_empty() {
        write_removals(&removals_path, &shard_names, &removed)?;
        write_refused(&removals_path.with_extension("refused.tsv"), &lists, &shard_names, &refused_removals)?;
    }

    let listed = counts_by_source(added.iter().map(|line| line.source), tables.len());
    let refused = counts_by_source(refused_additions.iter().map(|refused| refused.source), tables.len());
    for (table, path) in tables.iter().enumerate() {
        let counts = (read_counts[table], left_counts[table], refused[table], listed[table]);
        println!("{}	{} read	{} left out	{} refused	{} listed", path.display(), counts.0, counts.1, counts.2, counts.3);
    }
    let removed_counts = counts_by_source(removed.iter().map(|line| line.source), lists.len());
    let refused_removed = counts_by_source(refused_removals.iter().map(|refused| refused.source), lists.len());
    for (list, path) in lists.iter().enumerate() {
        let counts = (named[list].len(), matched[list], dropped[list], removed_counts[list], refused_removed[list]);
        println!(
            "{}	{} rows	{} matched	{} dropped from the write	{} removed from the bucket	{} refused",
            path.display(),
            counts.0,
            counts.1,
            counts.2,
            counts.3,
            counts.4
        );
    }
    let mut languages = BTreeMap::<&str, usize>::new();
    removed.iter().for_each(|line| *languages.entry(&line.language).or_default() += 1);
    let rows = added.iter().map(|line| (line.shard, line.row)).collect::<HashSet<_>>().len();
    println!(
        "{}	{} new captions on {rows} rows of {} shards	{} refused",
        new_captions.display(),
        added.len(),
        kept.len(),
        refused_additions.len()
    );
    if !arguments.remove.is_empty() {
        println!(
            "{}	{} captions to remove {languages:?}	{} refused",
            removals_path.display(),
            removed.len(),
            refused_removals.len()
        );
    }
    println!("{:.0} s, peak memory {}", start.elapsed().as_secs_f64(), worker_pools_and_footprint::peak_memory()?);
    Ok(())
}

fn main() -> Result<()> {
    let rules = Rules::new()?;
    match Arguments::parse().verb {
        Verb::Request(arguments) => request(&arguments, &rules),
        Verb::WriteBack(arguments) => write_back(&arguments),
    }
}

#[cfg(test)]
mod tests {
    use arrow::array::{ListBuilder, StringBuilder};
    use parquet::arrow::ArrowWriter;

    use super::*;

    fn write(path: &Path, columns: Vec<(&str, ArrayRef)>) {
        let batch = RecordBatch::try_from_iter(columns).unwrap();
        fs::create_dir_all(path.parent().unwrap()).unwrap();
        let mut writer = ArrowWriter::try_new(File::create(path).unwrap(), batch.schema(), None).unwrap();
        writer.write(&batch).unwrap();
        writer.close().unwrap();
    }

    #[test]
    fn a_listed_row_is_found_by_shard_and_row_and_must_hold_its_key() {
        let folder = tempfile::tempdir().unwrap();
        let (name, old) = ("set/v4/train/all-00000.parquet", "set/v1/train/all-00000.parquet");
        let mut originals = ListBuilder::new(StringBuilder::new());
        for _ in 0..2 {
            originals.values().append_value("A dog runs along the beach");
            originals.append(true);
        }
        let originals: ArrayRef = Arc::new(originals.finish());
        let digests =
            |keys: &[[u8; 32]]| -> ArrayRef { Arc::new(FixedSizeBinaryArray::try_from_iter(keys.iter()).unwrap()) };
        let shard = |key| vec![("key", key), ("original_caption_english", originals.clone())];
        write(&folder.path().join(name), shard(digests(&[[1; 32], [2; 32]])));
        write(&folder.path().join(old), shard(Arc::new(StringArray::from(vec!["0123456789abcdef"; 2]))));
        let list = folder.path().join("list.parquet");
        let (shards, rows): (ArrayRef, ArrayRef) =
            (Arc::new(StringArray::from(vec![name; 4])), Arc::new(Int64Array::from(vec![0, 0, 1, 7])));
        let steps: ArrayRef = Arc::new(Int64Array::from(vec![5, 3, 1, 2]));
        let keys = digests(&[[1; 32], [1; 32], [9; 32], [7; 32]]);
        write(&list, vec![("shard", shards), ("row", rows), ("key", keys), ("first_step", steps)]);

        let (rules, listed) = (Rules::new().unwrap(), read_list(&list).unwrap());
        let shard = read_shard(folder.path(), name, &listed[name], &[], &rules).unwrap();
        let requests: Vec<_> = shard.requests.iter().map(|request| (request.step, request.row, request.key)).collect();
        assert_eq!(requests, [(3, 0, [1; 32]); LANGUAGES_IN_ROW]);
        let counts = ["rows to translate", "rows whose key differs from the list's", "rows not found"];
        assert_eq!(counts.map(|kind| shard.counts[kind]), [1, 1, 1]);
        let mut old_row = Keys::default();
        old_row.push(KeyForm::Text, b"0123456789abcdef");
        let old_list = HashMap::from([(0, Listed { step: 0, key: old_row.get(0).owned() })]);
        assert!(read_shard(folder.path(), old, &old_list, &[], &rules).is_err());
    }

    fn lists(rows: &[&[&str]]) -> ArrayRef {
        let mut lists = ListBuilder::new(StringBuilder::new());
        for row in rows {
            lists.append_value(row.iter().map(|text| Some(*text)));
        }
        Arc::new(lists.finish())
    }

    fn texts(texts: &[&str]) -> ArrayRef {
        Arc::new(StringArray::from(texts.to_vec()))
    }

    fn digests(keys: &[u8]) -> ArrayRef {
        Arc::new(FixedSizeBinaryArray::try_from_iter(keys.iter().map(|&key| [key; 32])).unwrap())
    }

    /// A shard of three rows whose last holds a Chinese text of the large translator, a table of
    /// four texts for it, a list of articles and a list of skipped requests.
    fn write_back_fixture(folder: &Path, skipped_row: (i64, &str)) -> WriteBackArguments {
        let shard = "set/v4/train/all-00000.parquet";
        write(
            &folder.join("bucket").join(shard),
            vec![
                ("key", digests(&[1, 2, 3])),
                ("english", texts(&["a dog", "a cat", "a cup"])),
                ("translategemma27b_captions", lists(&[&[], &[], &["本文旧"]])),
                ("translategemma27b_languages", lists(&[&[], &[], &["zh"]])),
            ],
        );
        let table = folder.join("ready/third/set/large8-00000-00001.parquet");
        write(
            &table,
            vec![
                ("name", texts(&["set/v1/train/all-00000.parquet"; 4])),
                ("rows", Arc::new(Int64Array::from(vec![3; 4]))),
                ("row", Arc::new(Int64Array::from(vec![0, 0, 1, 2]))),
                ("key", digests(&[1, 1, 9, 3])),
                ("language", texts(&["de", "zh", "fr", "ja"])),
                ("text", texts(&["Ein Hund", "本文狗", "Un chat", "コップ"])),
                ("translator", texts(&["translategemma-27b"; 4])),
            ],
        );
        let articles = folder.join("article-zh.parquet");
        write(
            &articles,
            vec![
                ("shard", texts(&[shard; 3])),
                ("row", Arc::new(Int64Array::from(vec![0, 2, 2]))),
                ("key", digests(&[1, 3, 3])),
                ("language", texts(&["zh", "zh", "vi"])),
                ("text", texts(&["本文狗", "本文旧", "bài viết cũ"])),
                ("part", texts(&["third", "first", "first"])),
            ],
        );
        let skipped = folder.join("captions-skipped-zh-clips.parquet");
        let (row, language) = skipped_row;
        let columns: Vec<(&str, ArrayRef)> = vec![
            ("name", texts(&["set/v1/train/all-00000.parquet"])),
            ("row", Arc::new(Int64Array::from(vec![row]))),
            ("language", texts(&[language])),
        ];
        write(&skipped, columns);
        WriteBackArguments {
            tables: vec![folder.join("ready/third/*/*.parquet").display().to_string()],
            root: folder.join("bucket"),
            leave_out: vec![articles.clone()],
            skipped: vec![skipped],
            remove: vec![articles],
            stored: vec!["first".into(), "second".into()],
            output: folder.join("lists"),
            threads: None,
        }
    }

    #[test]
    fn written_back_texts_are_held_against_their_rows() {
        let folder = tempfile::tempdir().unwrap();
        let arguments = write_back_fixture(folder.path(), (1, "ko"));
        write_back(&arguments).unwrap();
        let shard = "set/v4/train/all-00000.parquet";
        let names =
            row_keys_and_fingerprints::fingerprint_rows(&folder.path().join("bucket").join(shard), &[0, 2]).unwrap();

        let names_of_columns = ["shard", "row", "key", "row_sha256", "model", "language", "text"];
        let added = read(&arguments.output.join("new-captions-third.parquet"), &names_of_columns).unwrap();
        let added = arrow::compute::concat_batches(&added[0].schema(), &added).unwrap();
        let column = |name: &str| added.column_by_name(name).unwrap().clone();
        let strings = |name: &str| {
            column(name).as_string::<i32>().iter().map(Option::unwrap).map(str::to_string).collect::<Vec<_>>()
        };
        assert_eq!(column("row").as_primitive::<Int64Type>().values().to_vec(), [0, 2]);
        assert_eq!(strings("shard"), [shard; 2]);
        assert_eq!(strings("key"), ["01".repeat(32), "03".repeat(32)]);
        assert_eq!(strings("row_sha256"), [names[&0].fingerprint.clone(), names[&2].fingerprint.clone()]);
        assert_eq!(
            (strings("model"), strings("language")),
            (vec![TRANSLATOR.1.to_string(); 2], vec!["de".to_string(), "ja".into()])
        );

        let lines = |name: &str| {
            fs::read_to_string(arguments.output.join(name))
                .unwrap()
                .lines()
                .skip(1)
                .map(str::to_string)
                .collect::<Vec<_>>()
        };
        let refused = lines("new-captions-third.refused.tsv");
        assert!(
            refused.len() == 1 && refused[0].contains(&format!("\t{shard}\t1\tfr\tthe row has the key")),
            "{refused:?}"
        );
        let removal = format!("{shard}\t2\t{}\ttranslategemma27b\tzh\t本文旧", names[&2].fingerprint);
        assert_eq!(lines("remove-third.tsv"), [removal]);
        let refused = lines("remove-third.refused.tsv");
        assert!(refused.len() == 1 && refused[0].contains(&format!("\t{shard}\t2\tvi\t")), "{refused:?}");
    }

    #[test]
    fn a_skipped_request_in_the_tables_writes_nothing() {
        let folder = tempfile::tempdir().unwrap();
        let arguments = write_back_fixture(folder.path(), (0, "de"));
        assert!(write_back(&arguments).is_err());
        assert!(!arguments.output.exists());
    }

    #[test]
    fn a_row_gets_its_old_languages_again_and_new_ones_up_to_two() {
        let without = ["mi".to_string()];
        assert_eq!(missing_languages(b"a", &["de"], &["fr", "de"], &without), ["fr"]);
        let topped = missing_languages(b"a", &[], &["fr", "mi"], &without);
        assert_eq!((topped.len(), topped[0].as_str()), (2, "fr"));
        assert!(missing_languages(b"a", &["de", "fr"], &["mi"], &without).is_empty());
    }

    #[test]
    fn languages_are_drawn_by_weight_from_the_key_alone() {
        assert_eq!(draw(b"a", 5, |_| false), draw(b"a", 5, |_| false));
        let count = |language| {
            (0..20_000).filter(|at| draw(at.to_string().as_bytes(), 1, |_| false) == [language]).count() as f64
        };
        let ratio = count("bn") / count("de");
        assert!((1.6..2.4).contains(&ratio), "{ratio}");
    }

    #[test]
    fn a_description_loses_its_lead_and_its_later_sentences() {
        let rules = Rules::new().unwrap();
        let text = "This close-up photo shows a man, Dr. Smith, at a desk. He reads.";
        assert_eq!(rules.shorten(text).as_deref(), Some("A man, Dr. Smith, at a desk."));
        assert_eq!(rules.shorten("This is the old harbour.\nBoats").as_deref(), Some("The old harbour."));
    }

    #[test]
    fn a_long_sentence_ends_at_the_last_clause_that_fits() {
        let rules = Rules::new().unwrap();
        let start = format!("A street{}", " of small houses".repeat(10));
        let text = format!("{start}, with trees and {}", "tall lamps ".repeat(10));
        assert_eq!(rules.shorten(&text).unwrap(), start);
        assert_eq!(rules.shorten(&"long ".repeat(60)), None);
    }

    #[test]
    fn a_caption_in_several_languages_gives_its_english() {
        assert_eq!(
            english_part("Deutsch: Ein Hafen English: A harbour at night Français: Un port"),
            Some("A harbour at night")
        );
        assert_eq!(english_part("Deutsch: Ein Hafen"), None);
        assert_eq!(english_part("A harbour"), Some("A harbour"));
    }

    #[test]
    fn next_to_and_close_cropped_are_not_motion() {
        let rules = Rules::new().unwrap();
        assert!(!rules.speaks_of_motion("a cup next to a closed-off door"));
        assert!(rules.speaks_of_motion("the next car"));
        assert!(rules.speaks_of_motion("a door closes"));
    }

    #[test]
    fn a_clip_with_only_long_captions_gives_the_first_sentence_of_one() {
        let rules = Rules::new().unwrap();
        let long = format!("The video depicts two men in an elevator. {}", "One of them sits. ".repeat(12));
        assert_eq!(rules.clip_texts(&[&long]), ["Two men in an elevator."]);
        assert_eq!(rules.clip_texts(&[&long, "A man sits down."]), ["A man sits down."]);
    }

    #[test]
    fn a_row_without_a_usable_caption_says_why() {
        let rules = Rules::new().unwrap();
        assert_eq!(rules.why_unusable(&[], false), "no English caption");
        assert_eq!(rules.why_unusable(&["Figurine by <PERSON>"], false), "an address, a file name or markup");
        assert_eq!(rules.why_unusable(&["Deutsch: Ein Hafen"], true), "not English");
    }
}
