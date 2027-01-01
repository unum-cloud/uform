//! Picks the English captions and the languages of listed rows, and writes them as tables of
//! requests for the translators, in the order in which training needs the rows. Sends the requests
//! of one translator to a host under a ceiling in dollars. Turns the tables that the translators
//! finished into the lists that `rewrite_bucket_shards write` reads, each text held against its row
//! in the shard.
//!
//! Spaces, words and letters are Python's, since a Python script picked the captions translated so
//! far. Unlike there, a clip whose captions are all too long is not left out.
//!
//! File: scripts/tools/translate_captions_and_texts.rs
//! Author: Ash Vardanian
//! Date: December 27, 2026

use std::borrow::Cow;
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::fs::{self, File};
use std::io::{Read, Write};
use std::num::NonZeroUsize;
use std::ops::Range;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant};

use anyhow::{Context, Result, ensure};
use arrow::array::{Array, ArrayRef, AsArray, BinaryArray, Int64Array, RecordBatch, StringArray};
use arrow::compute::cast;
use arrow::datatypes::{ArrowNativeType, DataType, Int64Type};
use clap::{Args, Parser, Subcommand};
use corpus_tools::library::row_keys_and_fingerprints::{Key, KeyForm, Keys};
use corpus_tools::library::text_columns_and_folding::{
    DEEPSEEK_V41_FLASH, HY_MT3_7B, INKLING_2_SMALL, TRANSLATEGEMMA_27B, TRANSLATORS, TextRows,
};
use corpus_tools::library::{parquet_and_tar_shards, row_keys_and_fingerprints, worker_pools_and_footprint};
use forkunion as fu;
use parquet::arrow::ProjectionMask;
use parquet::arrow::arrow_reader::{ArrowReaderMetadata, ParquetRecordBatchReaderBuilder};
use regex::Regex;
use serde::Deserialize;
use stringzilla as sz;
use unicode_properties::{GeneralCategoryGroup, UnicodeGeneralCategory};

const SEED: u64 = 20_261_227;
/// How many languages a row ends with at least, native or translated.
const LANGUAGES_IN_ROW: usize = 2;

/// A language of the draw.
#[derive(Debug, PartialEq)]
struct Language {
    code: &'static str,
    /// As a translator is told it.
    name: &'static str,
    weight: f64,
    /// The place in `TRANSLATORS` of the translator that passed its blind check.
    translator: Option<usize>,
    /// The translator that writes once what the read-back refuses.
    second_translator: Option<usize>,
    /// Whether its translator is left to reason before it answers, which the blind check asked for
    /// in some languages and which costs four to eight times as much.
    reasons: bool,
}

impl Language {
    const fn without_reasoning(self) -> Self {
        Self { reasons: false, ..self }
    }
}

const fn language(
    code: &'static str,
    name: &'static str,
    weight: f64,
    translator: Option<usize>,
    second_translator: Option<usize>,
) -> Language {
    Language { code, name, weight, translator, second_translator, reasons: true }
}

/// Every language: the priority ones, the wide ones, then the others by code.
const LANGUAGES: [Language; 37] = [
    language("hy", "Armenian", 2.0, Some(DEEPSEEK_V41_FLASH), Some(INKLING_2_SMALL)),
    language("ka", "Georgian", 2.0, Some(DEEPSEEK_V41_FLASH), Some(INKLING_2_SMALL)),
    language("th", "Thai", 2.0, Some(DEEPSEEK_V41_FLASH), None),
    language("ko", "Korean", 2.0, Some(INKLING_2_SMALL), None).without_reasoning(),
    language("he", "Hebrew", 2.0, Some(DEEPSEEK_V41_FLASH), Some(INKLING_2_SMALL)),
    language("kk", "Kazakh", 2.0, Some(DEEPSEEK_V41_FLASH), Some(HY_MT3_7B)),
    language("tr", "Turkish", 1.0, Some(DEEPSEEK_V41_FLASH), None).without_reasoning(),
    language("fa", "Persian", 2.0, Some(DEEPSEEK_V41_FLASH), None).without_reasoning(),
    language("ar", "Arabic", 2.0, Some(DEEPSEEK_V41_FLASH), None).without_reasoning(),
    language("fr", "French", 1.0, Some(DEEPSEEK_V41_FLASH), None).without_reasoning(),
    language("de", "German", 1.0, Some(DEEPSEEK_V41_FLASH), None).without_reasoning(),
    language("es", "Spanish", 1.0, Some(DEEPSEEK_V41_FLASH), None).without_reasoning(),
    language("pt", "Brazilian Portuguese", 1.0, Some(DEEPSEEK_V41_FLASH), None).without_reasoning(),
    language("bn", "Bengali", 2.0, Some(HY_MT3_7B), None),
    language("cs", "Czech", 1.0, Some(TRANSLATEGEMMA_27B), Some(HY_MT3_7B)),
    language("da", "Danish", 1.0, Some(TRANSLATEGEMMA_27B), None),
    language("el", "Greek", 2.0, Some(DEEPSEEK_V41_FLASH), None),
    language("fi", "Finnish", 1.0, Some(DEEPSEEK_V41_FLASH), None),
    language("fil", "Filipino", 2.0, Some(HY_MT3_7B), None),
    language("hi", "Hindi", 2.0, Some(HY_MT3_7B), None),
    language("hr", "Croatian", 1.0, Some(DEEPSEEK_V41_FLASH), None).without_reasoning(),
    language("hu", "Hungarian", 1.0, Some(DEEPSEEK_V41_FLASH), None).without_reasoning(),
    language("id", "Indonesian", 1.0, Some(TRANSLATEGEMMA_27B), None),
    language("it", "Italian", 1.0, Some(DEEPSEEK_V41_FLASH), None).without_reasoning(),
    language("ja", "Japanese", 1.0, Some(HY_MT3_7B), None),
    language("mi", "Maori", 2.0, None, None),
    language("nl", "Dutch", 1.0, Some(TRANSLATEGEMMA_27B), Some(HY_MT3_7B)),
    language("no", "Norwegian Bokmål", 2.0, Some(TRANSLATEGEMMA_27B), None),
    language("pl", "Polish", 1.0, Some(TRANSLATEGEMMA_27B), Some(HY_MT3_7B)),
    language("ro", "Romanian", 1.0, Some(DEEPSEEK_V41_FLASH), None).without_reasoning(),
    language("ru", "Russian", 2.0, Some(TRANSLATEGEMMA_27B), Some(HY_MT3_7B)),
    language("sv", "Swedish", 1.0, Some(TRANSLATEGEMMA_27B), None),
    language("sw", "Swahili", 2.0, Some(DEEPSEEK_V41_FLASH), None),
    language("te", "Telugu", 2.0, Some(HY_MT3_7B), None),
    language("uk", "Ukrainian", 2.0, Some(TRANSLATEGEMMA_27B), Some(HY_MT3_7B)),
    language("vi", "Vietnamese", 1.0, Some(DEEPSEEK_V41_FLASH), None),
    language("zh", "Simplified Chinese", 1.0, Some(TRANSLATEGEMMA_27B), Some(HY_MT3_7B)),
];
/// The column of the languages of the captions that Wikipedia's editions wrote.
const NATIVE_LANGUAGES: &str = "wikipedia_languages";
/// The columns of captions: short human ones in a list or one alone, originals, then descriptions.
const CAPTIONS: [&str; 5] =
    ["captions", "caption", "original_caption_english", "qwen3vl8b_caption_english", "qwen35_caption_english"];
/// Sets whose originals are in many languages, and sets whose originals describe no picture.
const MULTILINGUAL: [&str; 2] = ["wit", "datacomp-small"];
const NOT_CAPTIONS: [&str; 2] = ["fashion-iq", "doclaynet"];
/// In bytes; the most of a row's long description that a translator is shown beside its caption.
const CONTEXT_BYTES: usize = 600;
/// The translator reads all it has written under a name before each table of that name.
const TABLES_IN_NAME: usize = 100;
/// How often a call is made at most, while its host is busy or silent.
const ATTEMPTS: u32 = 4;
/// The pause after the first attempt, which doubles after each later one.
const FIRST_PAUSE: Duration = if cfg!(test) { Duration::from_millis(1) } else { Duration::from_secs(5) };

/// The place in `LANGUAGES` of a code, or of a tag that starts with one, as `zh-TW`.
fn language_place(tag: &str) -> Option<usize> {
    let code = tag.split('-').next()?;
    LANGUAGES.iter().position(|language| language.code == code)
}

/// Some of `LANGUAGES`, a bit for each by its place.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct LanguageSet(u64);

impl LanguageSet {
    fn of(place: usize) -> Self {
        Self(1 << place)
    }

    /// The languages that these tags name; a tag of no language of the draw names none.
    fn of_tags<'tags>(tags: impl IntoIterator<Item = &'tags str>) -> Self {
        tags.into_iter().filter_map(language_place).fold(Self::default(), |set, place| set.union(Self::of(place)))
    }

    fn contains(self, place: usize) -> bool {
        !self.intersection(Self::of(place)).is_empty()
    }

    fn is_empty(self) -> bool {
        self.0 == 0
    }

    fn len(self) -> usize {
        self.0.count_ones() as usize
    }

    fn union(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }

    fn intersection(self, other: Self) -> Self {
        Self(self.0 & other.0)
    }

    fn without(self, other: Self) -> Self {
        Self(self.0 & !other.0)
    }

    /// Its languages by their places, in the order of `LANGUAGES`.
    fn places(self) -> impl Iterator<Item = usize> + Clone {
        (0..LANGUAGES.len()).filter(move |&place| self.contains(place))
    }
}

/// Who writes which language, and the columns that say what a row holds; built once a run.
struct LanguageRoutes {
    /// The languages that have a translator.
    translated: LanguageSet,
    /// For each of `TRANSLATORS`, the languages it is a translator of.
    written_by: [LanguageSet; TRANSLATORS.len()],
    /// For each of `TRANSLATORS`, the name of its column of languages.
    language_columns: [String; TRANSLATORS.len()],
}

impl LanguageRoutes {
    fn new() -> Self {
        let mut routes = Self {
            translated: LanguageSet::default(),
            written_by: [LanguageSet::default(); TRANSLATORS.len()],
            language_columns: TRANSLATORS.map(|(_, columns)| format!("{columns}_languages")),
        };
        for (place, language) in LANGUAGES.iter().enumerate() {
            for translator in language.translator.into_iter().chain(language.second_translator) {
                routes.written_by[translator] = routes.written_by[translator].union(LanguageSet::of(place));
            }
            if language.translator.is_some() {
                routes.translated = routes.translated.union(LanguageSet::of(place));
            }
        }
        routes
    }

    /// The columns that `read_shard` reads of a shard.
    fn columns(&self) -> Vec<&str> {
        let mut columns = vec!["key", "item", NATIVE_LANGUAGES];
        columns.extend(self.language_columns.iter().map(String::as_str));
        columns.extend(CAPTIONS);
        columns
    }
}

/// What `request` asks of a listed row.
enum RequestedLanguages {
    /// The languages it holds from a translator that is not theirs, then drawn ones up to the least
    /// number; those of `without` stay as they are.
    Drawn { without: LanguageSet },
    /// Each of these.
    Each(LanguageSet),
}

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
    /// Sends the requests of one translator to a model, a caption a call, and writes the finished
    /// tables that `write-back` reads. The address of the model's host is read from
    /// `TRANSLATION_HOST_ADDRESS`, and its key, if it asks for one, from `TRANSLATION_HOST_KEY`.
    Send(SendArguments),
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
    /// Asks for each of these languages in every listed row that lacks it, and draws none
    #[arg(long, num_args = 1.., conflicts_with = "without")]
    languages: Vec<String>,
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

#[derive(Args)]
struct SendArguments {
    /// The tables of requests, or globs of them, as `tables/*/*.parquet`
    #[arg(long, num_args = 1.., required = true)]
    tables: Vec<String>,
    /// The translator whose requests are sent, by its name in the tables
    #[arg(long)]
    translator: String,
    /// The model, as its host names it
    #[arg(long)]
    model: String,
    /// What the host calls the effort of a model that does not reason, for the requests whose
    /// `reasoning` is `off`
    #[arg(long, default_value = "none")]
    no_reasoning_effort: String,
    /// What the host bills for a million tokens, read and then written, in dollars
    #[arg(long, num_args = 2, value_names = ["READ", "WRITTEN"], required = true)]
    dollars_a_million: Vec<f64>,
    /// The most that the run may cost: no call is made that could pass it, counting every call
    /// under way at the most that all its attempts can cost
    #[arg(long)]
    most_dollars: f64,
    /// The most tokens that one answer may take, its reasoning included
    #[arg(long, default_value_t = 8000)]
    most_tokens_written: u64,
    /// Calls at once
    #[arg(long, default_value = "16")]
    calls: NonZeroUsize,
    /// Folder of the finished tables, each under the name of its table of requests; a request that
    /// a table there answers is not sent again
    #[arg(long)]
    output: PathBuf,
}

/// A request by its places: the row's name among its shard's `keys` and `contexts`, its language
/// in `LANGUAGES`, its translator in `TRANSLATORS`, and its caption among its shard's `texts`.
#[derive(Clone, Copy)]
struct Request {
    /// The first step that draws the row; the rows that none draws come last.
    step: i64,
    row: usize,
    key: usize,
    language: usize,
    translator: usize,
    text: usize,
}

#[derive(Default)]
struct Shard {
    name: String,
    rows: usize,
    /// The names of the rows that have requests, each once.
    keys: Keys,
    /// The start of the long description of each of those rows, which settles what a word of its
    /// caption means; empty for a row without one.
    contexts: Vec<String>,
    /// The captions to translate, each once, however many languages ask for it.
    texts: Vec<String>,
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
    /// The place in `TRANSLATORS` of who wrote it.
    translator: usize,
    /// The rows of its shard when the text was requested.
    rows: usize,
    row: usize,
    key: (KeyForm, Vec<u8>),
    /// Its place in `LANGUAGES`.
    language: usize,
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
struct Line<'texts> {
    source: usize,
    shard: usize,
    row: usize,
    key: String,
    fingerprint: String,
    model: &'static str,
    language: &'texts str,
    text: &'texts str,
}

/// A text that no list gets, and why.
struct Refused<'texts> {
    source: usize,
    shard: usize,
    row: usize,
    language: &'texts str,
    reason: String,
}

/// What a worker keeps of its shards: the texts to write and to remove, those refused, and what
/// failed.
#[derive(Default)]
struct WriteBackWorker<'texts> {
    added: Vec<Line<'texts>>,
    removed: Vec<Line<'texts>>,
    refused_additions: Vec<Refused<'texts>>,
    refused_removals: Vec<Refused<'texts>>,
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

/// Appends the words of a text to `joined`, a space between two.
fn join_words_into(text: &str, joined: &mut String) {
    let start = joined.len();
    for word in words(text) {
        if joined.len() > start {
            joined.push(' ');
        }
        joined.push_str(word);
    }
}

fn join_words(text: &str) -> String {
    let mut joined = String::with_capacity(text.len());
    join_words_into(text, &mut joined);
    joined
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
        if !is_multilingual {
            return true;
        }
        // The function words it holds, a bit for each by its place in `ENGLISH_WORDS`
        let mut found = 0u32;
        for word in words(text) {
            if let Some(place) = ENGLISH_WORDS.iter().position(|known| known.eq_ignore_ascii_case(word)) {
                found |= 1 << place;
            }
        }
        found.count_ones() >= 2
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

    /// Appends the short English originals of a picture, or without them the start of its first
    /// description that has one.
    fn picture_texts<'row>(
        &self,
        originals: &[&str],
        mut descriptions: impl Iterator<Item = &'row str>,
        is_multilingual: bool,
        texts: &mut Vec<String>,
    ) {
        let first = texts.len();
        let originals = originals
            .iter()
            .filter(|text| !text.is_empty())
            .filter_map(|text| if is_multilingual { english_part(text) } else { Some(text) })
            .filter(|text| self.is_english(text, is_multilingual))
            .map(join_words)
            .filter(|text| fits(text))
            .map(lower_capitals);
        texts.extend(originals);
        if texts.len() == first {
            let described =
                descriptions.find_map(|text| self.shorten(text).filter(|text| self.is_english(text, false)));
            texts.extend(described.map(lower_capitals));
        }
    }

    /// Appends the short English captions of a clip or a recording, each once, or without them the
    /// start of its first long caption that has one.
    fn listed_caption_texts(&self, captions: &[&str], texts: &mut Vec<String>) {
        let first = texts.len();
        for caption in captions {
            let caption = caption.trim_matches(is_space);
            if !fits(caption) || !self.is_english(caption, false) {
                continue;
            }
            let text = lower_capitals(join_words(caption));
            if !texts[first..].contains(&text) {
                texts.push(text);
            }
        }
        if texts.len() == first {
            let mut long = captions.iter().filter(|text| text.len() >= LONGEST);
            let start = long.find_map(|text| self.shorten(text).filter(|text| self.is_english(text, false)));
            texts.extend(start.map(lower_capitals));
        }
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

/// The names of the rows of a batch: their keys, as text or as digests, or else their items.
fn keys_of(batch: &RecordBatch) -> Result<Keys> {
    let column = ["key", "item"].into_iter().find_map(|name| batch.column_by_name(name));
    let column = column.context("no column key or item")?;
    let mut keys = Keys::default();
    if !matches!(column.data_type(), DataType::Binary | DataType::FixedSizeBinary(16)) {
        keys.extend(column)?;
        return Ok(keys);
    }
    let mut push = |digest: Option<&[u8]>| {
        let digest = digest.filter(|digest| matches!(digest.len(), 16 | 32));
        keys.push(KeyForm::Digest, digest.context("a row is named by no digest of 16 or 32 bytes")?);
        anyhow::Ok(())
    };
    match column.data_type() {
        DataType::Binary => column.as_binary::<i32>().iter().try_for_each(&mut push)?,
        _ => column.as_fixed_size_binary().iter().try_for_each(&mut push)?,
    }
    Ok(keys)
}

fn read_list(path: &Path) -> Result<BTreeMap<String, ListedRows>> {
    let mut listed = BTreeMap::<String, ListedRows>::new();
    for batch in read(path, &["shard", "row", "key", "item", "first_step"])? {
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

/// Up to `count` of the `candidates`, and no more than `LANGUAGES_IN_ROW`, drawn by weight from the
/// row's key alone.
fn draw(key: &[u8], count: usize, candidates: LanguageSet) -> LanguageSet {
    let seed = sz::hash(key, SEED);
    // The lowest scores so far, rising, each with its language
    let mut lowest = [(f64::INFINITY, LanguageSet::default()); LANGUAGES_IN_ROW];
    let lowest = &mut lowest[..count.min(LANGUAGES_IN_ROW)];
    for place in candidates.places() {
        let language = &LANGUAGES[place];
        let uniform = (sz::hash(language.code, seed) as f64 + 1.0) / (u64::MAX as f64 + 2.0);
        let score = -uniform.ln() / language.weight;
        if let Some(rank) = lowest.iter().position(|&(kept, _)| score < kept) {
            lowest[rank..].rotate_right(1);
            lowest[rank] = (score, LanguageSet::of(place));
        }
    }
    lowest.iter().fold(LanguageSet::default(), |drawn, &(_, language)| drawn.union(language))
}

/// The languages to request for a row that holds `held` from any translator, and `settled` natively
/// or from a translator of theirs.
fn missing_languages(
    key: &[u8],
    held: LanguageSet,
    settled: LanguageSet,
    routes: &LanguageRoutes,
    requested: &RequestedLanguages,
) -> LanguageSet {
    match *requested {
        RequestedLanguages::Each(wanted) => wanted.intersection(routes.translated).without(settled),
        RequestedLanguages::Drawn { without } => {
            let open = routes.translated.without(without);
            let present = held.union(settled).without(without);
            let lacking = LANGUAGES_IN_ROW.saturating_sub(present.len());
            let replaced = held.without(settled).intersection(open);
            replaced.union(draw(key, lacking, open.without(held).without(settled)))
        }
    }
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

/// Where a row's captions worth translating are, by what its shard holds.
#[derive(Clone, Copy)]
enum CaptionSource {
    /// Originals and descriptions.
    Picture,
    /// Short human captions, those that speak of motion first.
    Clip,
    /// Short human captions.
    Recording,
}

fn caption_source(path: &Path) -> Result<CaptionSource> {
    let schema = ParquetRecordBatchReaderBuilder::try_new(File::open(path)?)?.schema().clone();
    let has = |name: &str| schema.column_with_name(name).is_some();
    Ok(match (has("captions") || has("caption"), has("audio")) {
        (false, _) => CaptionSource::Picture,
        (true, false) => CaptionSource::Clip,
        (true, true) => CaptionSource::Recording,
    })
}

/// Appends the captions of a row that are worth translating, in an order drawn from its key, and
/// says where they lie in `texts`; those of a clip that speak of motion come first.
fn row_texts(
    rules: &Rules,
    key: &[u8],
    set: &str,
    captions: [&[&str]; 4],
    source: CaptionSource,
    texts: &mut Vec<String>,
) -> Range<usize> {
    let [listed, originals, descriptions, more_descriptions] = captions;
    let first = texts.len();
    let is_clip = matches!(source, CaptionSource::Clip);
    match source {
        CaptionSource::Clip | CaptionSource::Recording => rules.listed_caption_texts(listed, texts),
        CaptionSource::Picture => {
            let originals = if NOT_CAPTIONS.contains(&set) { &[] } else { originals };
            let descriptions = [descriptions, more_descriptions].into_iter().filter_map(|texts| texts.first().copied());
            rules.picture_texts(originals, descriptions, MULTILINGUAL.contains(&set), texts);
        }
    }
    // One caption, as most pictures have, needs no order and no keys of a sort
    if texts.len() - first > 1 {
        let seed = sz::hash(key, SEED);
        texts[first..].sort_by_cached_key(|text| (is_clip && !rules.speaks_of_motion(text), sz::hash(text, seed)));
    }
    first..texts.len()
}

/// Fills `texts` with the row's strings of a column that the shard may lack.
fn fill_row<'batch>(rows: &Option<TextRows<'batch>>, row: usize, texts: &mut Vec<&'batch str>) {
    match rows {
        Some(rows) => rows.row(row, texts),
        None => texts.clear(),
    }
}

fn read_shard(
    root: &Path,
    name: &str,
    listed: &ListedRows,
    columns: &[&str],
    routes: &LanguageRoutes,
    requested: &RequestedLanguages,
    rules: &Rules,
) -> Result<Shard> {
    let path = root.join(name);
    let set = name.split('/').next().unwrap();
    let source = parquet_and_tar_shards::retry(&path, || caption_source(&path))?;
    let batches = parquet_and_tar_shards::retry(&path, || read(&path, columns))?;
    let mut shard = Shard { name: name.to_string(), ..Shard::default() };
    for batch in &batches {
        let keys = keys_of(batch)?;
        let rows_of = |name: &str| batch.column_by_name(name).map(TextRows::new).transpose();
        let mut translated: [Option<TextRows>; TRANSLATORS.len()] = std::array::from_fn(|_| None);
        for (rows, name) in translated.iter_mut().zip(&routes.language_columns) {
            *rows = rows_of(name)?;
        }
        let native = rows_of(NATIVE_LANGUAGES)?;
        // A shard holds `captions` or `caption`, and `TextRows` reads either
        let listed_captions = match rows_of(CAPTIONS[0])? {
            Some(rows) => Some(rows),
            None => rows_of(CAPTIONS[1])?,
        };
        let caption_rows = [listed_captions, rows_of(CAPTIONS[2])?, rows_of(CAPTIONS[3])?, rows_of(CAPTIONS[4])?];
        // What one row holds, in buffers that every row of the batch refills
        let mut languages = Vec::new();
        let mut captions: [Vec<&str>; 4] = std::array::from_fn(|_| Vec::new());
        for at in 0..batch.num_rows() {
            let (row, key) = (shard.rows + at, keys.get(at));
            let Some(listed) = listed.get(&row) else { continue };
            if (key.form, key.bytes) != (listed.key.0, listed.key.1.as_slice()) {
                *shard.counts.entry("rows whose key differs from the list's").or_default() += 1;
                continue;
            }
            ensure!(key.form == KeyForm::Digest, "row {row} of {name} has the key {key}, not a digest");
            let (mut held, mut settled) = (LanguageSet::default(), LanguageSet::default());
            for (rows, written) in translated.iter().zip(routes.written_by) {
                fill_row(rows, at, &mut languages);
                let of_translator = LanguageSet::of_tags(languages.iter().copied());
                held = held.union(of_translator);
                settled = settled.union(of_translator.intersection(written));
            }
            fill_row(&native, at, &mut languages);
            settled = settled.union(LanguageSet::of_tags(languages.iter().copied()));
            let missing = missing_languages(key.bytes, held, settled, routes, requested);
            if missing.is_empty() {
                *shard.counts.entry("rows that lack nothing").or_default() += 1;
                continue;
            }
            for (rows, texts) in caption_rows.iter().zip(&mut captions) {
                fill_row(rows, at, texts);
            }
            let [listed_texts, originals, descriptions, more_descriptions] = &captions;
            let texts = row_texts(
                rules,
                key.bytes,
                set,
                [listed_texts, originals, descriptions, more_descriptions],
                source,
                &mut shard.texts,
            );
            if texts.is_empty() {
                *shard.counts.entry("rows without a usable caption").or_default() += 1;
                let first = captions.iter().flatten().find(|text| !text.is_empty());
                let first = first.map_or(&[][..], std::slice::from_ref);
                *shard.unusable.entry(rules.why_unusable(first, MULTILINGUAL.contains(&set))).or_default() += 1;
                continue;
            }
            *shard.counts.entry("rows to translate").or_default() += 1;
            let key_place = shard.keys.len();
            shard.keys.push(KeyForm::Digest, key.bytes);
            let description = more_descriptions.first().or(descriptions.first()).copied().unwrap_or_default();
            shard.contexts.push(description[..description.floor_char_boundary(CONTEXT_BYTES)].to_string());
            for (language, text) in missing.places().zip(texts.cycle()) {
                let kind = if held.contains(language) {
                    "requests in place of another translator"
                } else {
                    "requests in a new language"
                };
                *shard.counts.entry(kind).or_default() += 1;
                let translator = LANGUAGES[language].translator.context("a requested language has no translator")?;
                shard.requests.push(Request { step: listed.step, row, key: key_place, language, translator, text });
            }
        }
        shard.rows += batch.num_rows();
    }
    *shard.counts.entry("rows not found").or_default() += listed.keys().filter(|&&row| row >= shard.rows).count();
    Ok(shard)
}

/// Writes a table in the translator's own form: `name`, `rows`, `row`, `key`, `language`,
/// `translator`, `reasoning`, `text`, `context`.
fn write_table(path: &Path, requests: &[(&Shard, &Request)]) -> Result<u64> {
    let texts = |text: for<'shard> fn(&'shard Shard, &Request) -> &'shard str| {
        let texts = requests.iter().map(|&(shard, request)| text(shard, request));
        Arc::new(StringArray::from_iter_values(texts)) as ArrayRef
    };
    let numbers = |number: fn(&(&Shard, &Request)) -> usize| -> Result<ArrayRef> {
        let numbers = requests.iter().map(|request| i64::try_from(number(request))).collect::<Result<Vec<_>, _>>()?;
        Ok(Arc::new(Int64Array::from(numbers)))
    };
    let keys = BinaryArray::from_iter_values(requests.iter().map(|(shard, request)| shard.keys.get(request.key).bytes));
    let batch = RecordBatch::try_from_iter_with_nullable([
        ("name", texts(|shard, _| &shard.name), false),
        ("rows", numbers(|(shard, _)| shard.rows)?, false),
        ("row", numbers(|(_, request)| request.row)?, false),
        ("key", Arc::new(keys) as ArrayRef, false),
        ("language", texts(|_, request| LANGUAGES[request.language].code), false),
        ("translator", texts(|_, request| TRANSLATORS[request.translator].0), false),
        ("reasoning", texts(|_, request| if LANGUAGES[request.language].reasons { "as served" } else { "off" }), false),
        ("text", texts(|shard, request| &shard.texts[request.text]), false),
        ("context", texts(|shard, request| &shard.contexts[request.key]), false),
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
    let routes = LanguageRoutes::new();
    for code in arguments.without.iter().chain(&arguments.languages) {
        ensure!(language_place(code).is_some(), "{code} is not a language of the draw");
    }
    let wanted = LanguageSet::of_tags(arguments.languages.iter().map(String::as_str));
    ensure!(wanted.without(routes.translated).is_empty(), "a language of --languages has no translator");
    let requested = if arguments.languages.is_empty() {
        RequestedLanguages::Drawn { without: LanguageSet::of_tags(arguments.without.iter().map(String::as_str)) }
    } else {
        RequestedLanguages::Each(wanted)
    };
    let columns = routes.columns();
    let listed: Vec<_> = read_list(&arguments.rows)?.into_iter().collect();
    println!("{} rows listed in {} shards", listed.iter().map(|(_, rows)| rows.len()).sum::<usize>(), listed.len());
    let mut pool = worker_pools_and_footprint::spawn(None)?;
    let mut workers: Vec<Worker> = (0..pool.threads_count()).map(|_| Worker::default()).collect();
    let shards = fu::ParallelRange::new(0..listed.len());
    fu::fold_with_scratch(&mut pool, shards, fu::DynamicScheduler, &mut workers, |worker, at, _, _| {
        let (name, rows) = &listed[at];
        match read_shard(&arguments.root, name, rows, &columns, &routes, &requested, rules) {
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
                let (name, code) = (translators.as_string::<i32>().value(at), languages.as_string::<i32>().value(at));
                let translator = TRANSLATORS.iter().position(|(known, _)| *known == name);
                let translator = translator.zip(language_place(code)).filter(|&(translator, language)| {
                    let language = &LANGUAGES[language];
                    language.translator == Some(translator) || language.second_translator == Some(translator)
                });
                let (translator, language) =
                    translator.with_context(|| format!("{} holds a text of {name} in {code}", path.display()))?;
                let translation = Translation {
                    table,
                    translator,
                    rows: usize::try_from(counts.as_primitive::<Int64Type>().value(at))?,
                    row: usize::try_from(rows.as_primitive::<Int64Type>().value(at))?,
                    key: keys.get(at).owned(),
                    language,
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
    let models: Vec<_> = TRANSLATORS
        .into_iter()
        .map(|(_, model)| model)
        .filter(|model| schema.index_of(&format!("{model}_captions")).is_ok())
        .collect();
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

/// The name of every row of a shard, its `key` or else its `item`, in one buffer.
fn names_of(
    open: &impl Fn() -> Result<ParquetRecordBatchReaderBuilder<File>>,
    footer: &ArrowReaderMetadata,
) -> Result<Keys> {
    let schema = footer.schema();
    let column = schema.index_of("key").or_else(|_| schema.index_of("item"))?;
    let mask = ProjectionMask::roots(footer.parquet_schema(), [column]);
    let mut names = Keys::default();
    for batch in open()?.with_projection(mask).build()? {
        keys_of(&batch?)?.iter().for_each(|key| names.push(key.form, key.bytes));
    }
    Ok(names)
}

/// Holds the texts of one shard against its rows. A new text needs the row's key and the shard's
/// count of rows, and a text to remove needs to stand in its row; each gets the row's fingerprint.
fn check_shard<'texts>(
    root: &Path,
    shard: usize,
    name: &str,
    translations: &'texts [Translation],
    removals: &[(usize, &'texts Named)],
    worker: &mut WriteBackWorker<'texts>,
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
    let names = parquet_and_tar_shards::retry(&path, || names_of(&open, &footer))?;
    for translation in translations {
        let named = Key { form: translation.key.0, bytes: &translation.key.1 };
        let reason = match row_names.get(&translation.row).filter(|_| translation.rows == count) {
            None => format!("the shard has {count} rows, and the table {}", translation.rows),
            Some(_) if names.get(translation.row) != named => {
                format!("the row has the key {}, and the table {named}", names.get(translation.row))
            }
            Some(found) => {
                worker.added.push(Line {
                    source: translation.table,
                    shard,
                    row: translation.row,
                    key: found.key.clone(),
                    fingerprint: found.fingerprint.clone(),
                    model: TRANSLATORS[translation.translator].1,
                    language: LANGUAGES[translation.language].code,
                    text: &translation.text,
                });
                continue;
            }
        };
        let (row, language) = (translation.row, LANGUAGES[translation.language].code);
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
        let (row, language) = (named.row, named.language.as_str());
        let Some((found, &(model, ..))) = row_names.get(&row).zip(model) else {
            let reason = "the row holds no such text in that language".into();
            worker.refused_removals.push(Refused { source: list, shard, row, language, reason });
            continue;
        };
        let (key, fingerprint, text) = (found.key.clone(), found.fingerprint.clone(), named.text.as_str());
        worker.removed.push(Line { source: list, shard, row, key, fingerprint, model, language, text });
    }
    Ok(())
}

/// Writes the new texts as `rewrite_bucket_shards write --new-captions` reads them.
fn write_new_captions(path: &Path, shard_names: &[&str], lines: &[Line]) -> Result<()> {
    let texts = |text: for<'line> fn(&'line Line) -> &'line str| {
        Arc::new(StringArray::from_iter_values(lines.iter().map(text))) as ArrayRef
    };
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
        ("language", texts(|line| line.language)),
        ("text", texts(|line| line.text)),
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
        let fields = [shard_names[line.shard], &row, &line.fingerprint, line.model, line.language, line.text];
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
            &[&source, shard_names[refused.shard], &row, refused.language, &refused.reason],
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
    // Where the lists' texts stand, borrowed from the lists
    fn places(texts: &[Named]) -> HashSet<(&str, usize, &str)> {
        texts.iter().map(|text| (text.shard.as_str(), text.row, text.language.as_str())).collect()
    }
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
            let place = (shard.as_str(), translation.row, LANGUAGES[translation.language].code);
            for (list, _) in skipped.iter().enumerate().filter(|(_, places)| places.contains(&place)) {
                let (table, row, language) = (tables[translation.table].display(), place.1, place.2);
                eprintln!(
                    "fault	{table}	row {row} of {shard} in {language}	named by {}",
                    skipped_paths[list].display()
                );
                faults += 1;
            }
            let matching = || (0..lists.len()).filter(|&list| left_out[list].contains(&place));
            matching().for_each(|list| matched[list] += 1);
            if let Some(list) = matching().next() {
                dropped[list] += 1;
                left_counts[translation.table] += 1;
            } else {
                keeping.push(translation);
            }
        }
        let twice = keeping.windows(2).find(|pair| (pair[0].row, pair[0].language) == (pair[1].row, pair[1].language));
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
        |one: &Line, other: &Line| (one.shard, one.row, one.language).cmp(&(other.shard, other.row, other.language));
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
    removed.iter().for_each(|line| *languages.entry(line.language).or_default() += 1);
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

/// What a host answers a chat completion with, as far as it is read, borrowed from the answer.
#[derive(Deserialize)]
struct Completion<'answer> {
    #[serde(borrow)]
    choices: Vec<CompletionChoice<'answer>>,
    #[serde(default)]
    usage: Option<CompletionUsage>,
}

#[derive(Deserialize)]
struct CompletionChoice<'answer> {
    #[serde(borrow)]
    message: CompletionMessage<'answer>,
    /// `stop` for a whole answer. A host that states nothing has not said that it cut the
    /// answer, so that one counts as whole too.
    #[serde(borrow, default)]
    finish_reason: Option<Cow<'answer, str>>,
}

#[derive(Deserialize)]
struct CompletionMessage<'answer> {
    #[serde(borrow, default)]
    content: Option<Cow<'answer, str>>,
}

#[derive(Deserialize)]
struct CompletionUsage {
    #[serde(default)]
    prompt_tokens: u64,
    #[serde(default)]
    completion_tokens: u64,
}

/// Why a call gave no translation; none of them names the host's address or its key.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum Failure {
    /// The host refused with this status.
    Status(u16),
    NoAnswer,
    AnswerCutOff,
    AnswerWithoutText,
    UnknownLanguage,
    JournalNotWritten,
}

/// What a worker of `send` keeps: its connection, the buffers that every call of it refills, and
/// what came back for the table under way.
struct Sender {
    /// Its place among the workers, which names its journal.
    number: usize,
    agent: ureq::Agent,
    /// The header that carries the host's key, or nothing for a host that asks for none.
    authorization: String,
    prompt: String,
    body: Vec<u8>,
    answer: Vec<u8>,
    /// The translations, end to end.
    texts: String,
    /// Where each translation lies in `texts`, with the place of its request in the table.
    answers: Vec<(usize, Range<usize>)>,
    /// Where each of those answers is written as it arrives, so that a stop loses none paid for.
    journal: Option<File>,
    read_tokens: u64,
    written_tokens: u64,
    /// What its answers of the round were billed, in trillionths of a dollar.
    billed: u64,
    /// The most that its attempts of the round without an answer or a bill in it can have cost.
    held: u64,
    /// The host refused it for lack of funds, and it makes no further call.
    is_out_of_funds: bool,
    failures: BTreeMap<Failure, usize>,
}

/// The money of a run, in trillionths of a dollar. Only the main thread changes it, between rounds.
struct Purse {
    read_price: u64,
    written_price: u64,
    most: u64,
    /// What the answers so far were billed, and `held_as_spent`.
    spent: u64,
    /// The most that the attempts without an answer can have cost, as the host may bill them.
    held_as_spent: u64,
}

impl Purse {
    fn new(arguments: &SendArguments) -> Self {
        let trillionths = |dollars: f64| (dollars * 1e12).round() as u64;
        Self {
            read_price: trillionths(arguments.dollars_a_million[0] / 1e6),
            written_price: trillionths(arguments.dollars_a_million[1] / 1e6),
            most: trillionths(arguments.most_dollars),
            spent: 0,
            held_as_spent: 0,
        }
    }

    fn cost(&self, read: u64, written: u64) -> u64 {
        read.saturating_mul(self.read_price).saturating_add(written.saturating_mul(self.written_price))
    }

    /// The most that one attempt can cost. A token is never shorter than a byte, so the prompt's
    /// bytes bound its tokens.
    fn most_of_attempt(&self, prompt_bytes: usize, most_tokens_written: u64) -> u64 {
        self.cost(prompt_bytes as u64, most_tokens_written)
    }

    /// How many of the next calls, in order, fit what is left if every attempt of each is billed.
    /// A prompt is given by its bytes, or as `None` where no call will be made.
    fn admit(&self, prompts: impl Iterator<Item = Option<usize>>, most_tokens_written: u64) -> usize {
        let mut left = self.most.saturating_sub(self.spent);
        let fits = |prompt: &Option<usize>| {
            let attempt = prompt.map_or(0, |bytes| self.most_of_attempt(bytes, most_tokens_written));
            let rest = left.checked_sub(attempt.saturating_mul(ATTEMPTS.into()));
            left = rest.unwrap_or(left);
            rest.is_some()
        };
        prompts.take_while(fits).count()
    }

    /// Takes over what a worker counted in a round.
    fn merge(&mut self, sender: &mut Sender) {
        let (billed, held) = (std::mem::take(&mut sender.billed), std::mem::take(&mut sender.held));
        self.spent = self.spent.saturating_add(billed).saturating_add(held);
        self.held_as_spent = self.held_as_spent.saturating_add(held);
    }
}

/// What a translator is told, in parts: the caption alone, or after the start of its row's long
/// description, which settles what a word of it means. Nothing else of the row goes out.
fn prompt_parts<'text>(language: &'text str, caption: &'text str, context: &'text str) -> [&'text str; 6] {
    let (lead, ask) = if context.is_empty() {
        ("", "Translate the following caption into ")
    } else {
        ("The picture is described as: ", "\nTranslate only the following caption of it into ")
    };
    [lead, context, ask, language, ", and output only the translation:\n\n", caption]
}

/// How a request ended.
enum Sent {
    /// With a translation, which lies here in the worker's `texts`.
    Answered(Range<usize>),
    /// With a text that the host stopped before its end, and billed.
    CutOff,
    /// The host refused with this status, and bills nothing for one from 400 to 499.
    Refused(u16),
    /// No answer came, or none that reads as one; the host may have billed the call.
    Unanswered,
}

/// Writes a chat completion's call into `body`, which is emptied first.
fn write_call(body: &mut Vec<u8>, arguments: &SendArguments, reasons: bool, prompt: &str) -> Result<()> {
    body.clear();
    body.extend_from_slice(br#"{"model":"#);
    serde_json::to_writer(&mut *body, &arguments.model)?;
    write!(body, r#","temperature":0,"max_tokens":{}"#, arguments.most_tokens_written)?;
    if !reasons {
        body.extend_from_slice(br#","reasoning_effort":"#);
        serde_json::to_writer(&mut *body, &arguments.no_reasoning_effort)?;
    }
    body.extend_from_slice(br#","messages":[{"role":"user","content":"#);
    serde_json::to_writer(&mut *body, prompt)?;
    body.extend_from_slice(b"}]}");
    Ok(())
}

impl Sender {
    /// Asks the model for the translation of `self.prompt`, reasoning or not, counts what each
    /// attempt cost, and appends the translation to `self.texts`. A busy or silent host is asked
    /// again, and one that refuses for lack of funds, 402, is not.
    fn translate(&mut self, address: &str, reasons: bool, arguments: &SendArguments, purse: &Purse) -> Sent {
        if write_call(&mut self.body, arguments, reasons, &self.prompt).is_err() {
            return Sent::Unanswered;
        }
        let most_of_attempt = purse.most_of_attempt(self.prompt.len(), arguments.most_tokens_written);
        let mut attempts = 1;
        loop {
            let post = self.agent.post(address).header("Content-Type", "application/json");
            let post =
                if self.authorization.is_empty() { post } else { post.header("Authorization", &self.authorization) };
            self.answer.clear();
            let sent = match post.send(&self.body[..]) {
                Err(ureq::Error::StatusCode(status)) => Sent::Refused(status),
                Err(_) => Sent::Unanswered,
                Ok(mut reply) => match reply.body_mut().as_reader().read_to_end(&mut self.answer) {
                    Err(_) => Sent::Unanswered,
                    Ok(_) => match serde_json::from_slice::<Completion>(&self.answer) {
                        Err(_) => Sent::Unanswered,
                        Ok(completion) => {
                            match &completion.usage {
                                Some(usage) => {
                                    let billed = purse.cost(usage.prompt_tokens, usage.completion_tokens);
                                    self.billed = self.billed.saturating_add(billed);
                                    self.read_tokens += usage.prompt_tokens;
                                    self.written_tokens += usage.completion_tokens;
                                }
                                None => self.held += most_of_attempt,
                            }
                            let choice = completion.choices.first();
                            let finish_reason = choice.and_then(|choice| choice.finish_reason.as_deref());
                            if finish_reason.is_some_and(|reason| reason != "stop") {
                                return Sent::CutOff;
                            }
                            let start = self.texts.len();
                            let content = choice.and_then(|choice| choice.message.content.as_deref());
                            join_words_into(content.unwrap_or_default(), &mut self.texts);
                            return Sent::Answered(start..self.texts.len());
                        }
                    },
                },
            };
            // A gateway may fail after the model answered and was billed.
            if !matches!(sent, Sent::Refused(400..=499)) {
                self.held += most_of_attempt;
            }
            if attempts == ATTEMPTS || matches!(sent, Sent::Refused(400..=407 | 409..=428 | 430..=499)) {
                return sent;
            }
            std::thread::sleep(FIRST_PAUSE * (1 << (attempts - 1)));
            attempts += 1;
        }
    }

    /// Writes an answer, which lies in `self.texts`, to the worker's journal of the table before it
    /// counts as had.
    fn keep_answer(&mut self, finished: &Path, at: usize, text: Range<usize>) -> Result<()> {
        if self.journal.is_none() {
            let path = finished.with_extension(format!("journal-{}", self.number));
            self.journal = Some(File::options().create(true).append(true).open(path)?);
        }
        let journal = self.journal.as_mut().context("no journal")?;
        writeln!(journal, "{at}\t{}", &self.texts[text.clone()])?;
        journal.sync_data()?;
        self.answers.push((at, text));
        Ok(())
    }

    fn fail(&mut self, failure: Failure) {
        *self.failures.entry(failure).or_default() += 1;
    }
}

/// Translations read from journals, each with the place of its request in the table of requests.
type Recovered = Vec<(usize, String)>;

/// The journals that workers left beside a finished table, and the answers in them, each with the
/// place of its request in the table of requests; a last line cut by a stop is left out.
fn read_journals(finished: &Path) -> Result<(Vec<PathBuf>, Recovered)> {
    let pattern = format!("{}-*", glob::Pattern::escape(&finished.with_extension("journal").display().to_string()));
    let (mut journals, mut answers) = (Vec::new(), Vec::new());
    for journal in glob::glob(&pattern)? {
        let journal = journal?;
        let lines = fs::read_to_string(&journal)?;
        let whole = lines.rfind('\n').map_or("", |end| &lines[..end]);
        let kept = whole.lines().filter_map(|line| line.split_once('\t'));
        answers.extend(kept.filter_map(|(at, text)| Some((at.parse().ok()?, text.to_string()))));
        journals.push(journal);
    }
    Ok((journals, answers))
}

/// The requests that a finished table answers already, by shard, row and language.
fn answered_in(finished: &RecordBatch) -> Result<HashSet<(&str, i64, &str)>> {
    let texts = |name: &str| finished.column_by_name(name).and_then(|column| column.as_string_opt::<i32>());
    let rows = finished.column_by_name("row").and_then(|column| column.as_primitive_opt::<Int64Type>());
    let columns = texts("name").zip(rows).zip(texts("language"));
    let ((names, rows), languages) = columns.context("a finished table lacks name, row or language")?;
    Ok((0..finished.num_rows()).map(|at| (names.value(at), rows.value(at), languages.value(at))).collect())
}

/// Sends the requests of one table that neither its finished table nor a journal answers yet, and
/// writes that table again with the new answers, whether or not the money held, which it returns.
fn send_table(
    table: &Path,
    finished: &Path,
    address: &str,
    arguments: &SendArguments,
    purse: &mut Purse,
    pool: &mut fu::ThreadPool,
    senders: &mut [Sender],
) -> Result<bool> {
    let batches =
        read(table, &["name", "rows", "row", "key", "language", "translator", "reasoning", "text", "context"])?;
    let Some(first) = batches.first() else { return Ok(true) };
    let requests = arrow::compute::concat_batches(&first.schema(), &batches)?;
    let texts = |name: &str| -> Result<&StringArray> {
        let column = requests.column_by_name(name).with_context(|| format!("no column {name}"))?;
        column.as_string_opt::<i32>().with_context(|| format!("the column {name} holds no texts"))
    };
    let (names, translators, languages) = (texts("name")?, texts("translator")?, texts("language")?);
    let (captions, contexts, reasonings) = (texts("text")?, texts("context")?, texts("reasoning")?);
    let rows = requests.column_by_name("row").and_then(|column| column.as_primitive_opt::<Int64Type>());
    let rows = rows.context("the column row holds no numbers")?;
    let columns = ["name", "rows", "row", "key", "language", "translator", "text", "caption"];
    let earlier = if finished.exists() { read(finished, &columns)? } else { Vec::new() };
    let earlier = match earlier.first() {
        Some(first) => Some(arrow::compute::concat_batches(&first.schema(), &earlier)?),
        None => None,
    };
    let answered = earlier.as_ref().map(answered_in).transpose()?.unwrap_or_default();
    let is_answered = |at: usize| answered.contains(&(names.value(at), rows.value(at), languages.value(at)));
    fs::create_dir_all(finished.parent().context("no folder")?)?;
    // Answers that a stopped run paid for and never put into the finished table
    let (journals, mut recovered) = read_journals(finished)?;
    recovered.retain(|&(at, _)| at < requests.num_rows() && !is_answered(at));
    recovered.sort_unstable_by_key(|&(at, _)| at);
    recovered.dedup_by_key(|&mut (at, _)| at);
    let mine: Vec<usize> = (0..requests.num_rows())
        .filter(|&at| translators.value(at) == arguments.translator && !is_answered(at))
        .filter(|at| recovered.binary_search_by_key(at, |&(at, _)| at).is_err())
        .collect();
    let prompt_of = |at: usize| {
        let language = language_place(languages.value(at))?;
        Some(prompt_parts(LANGUAGES[language].name, captions.value(at), contexts.value(at)))
    };
    let bytes_of = |&at: &usize| prompt_of(at).map(|parts| parts.iter().map(|part| part.len()).sum());
    let mut sent = 0;
    let money_held = loop {
        let admitted = purse.admit(mine[sent..].iter().map(bytes_of), arguments.most_tokens_written);
        if admitted == 0 {
            break sent == mine.len();
        }
        let round = &mine[sent..sent + admitted];
        let calls = fu::ParallelRange::new(0..admitted);
        fu::fold_with_scratch(pool, calls, fu::DynamicScheduler, senders, |sender, call, _, _| {
            if sender.is_out_of_funds {
                return;
            }
            let at = round[call];
            let Some(parts) = prompt_of(at) else { return sender.fail(Failure::UnknownLanguage) };
            sender.prompt.clear();
            sender.prompt.extend(parts);
            match sender.translate(address, reasonings.value(at) != "off", arguments, purse) {
                Sent::Answered(text) if text.is_empty() => sender.fail(Failure::AnswerWithoutText),
                Sent::Answered(text) => {
                    if sender.keep_answer(finished, at, text.clone()).is_err() {
                        sender.texts.truncate(text.start);
                        sender.fail(Failure::JournalNotWritten);
                    }
                }
                Sent::CutOff => sender.fail(Failure::AnswerCutOff),
                Sent::Refused(status) => {
                    sender.is_out_of_funds = status == 402;
                    sender.fail(Failure::Status(status));
                }
                Sent::Unanswered => sender.fail(Failure::NoAnswer),
            }
        })?;
        senders.iter_mut().for_each(|sender| purse.merge(sender));
        if senders.iter().any(|sender| sender.is_out_of_funds) {
            break false;
        }
        sent += admitted;
    };
    let (mut tokens, mut failures) = ([0u64; 2], BTreeMap::<Failure, usize>::new());
    let mut answers: Vec<(usize, &str)> = recovered.iter().map(|(at, text)| (*at, text.as_str())).collect();
    for sender in senders.iter() {
        answers.extend(sender.answers.iter().map(|(at, text)| (*at, &sender.texts[text.clone()])));
        tokens = [tokens[0] + sender.read_tokens, tokens[1] + sender.written_tokens];
        sender.failures.iter().for_each(|(failure, count)| *failures.entry(*failure).or_default() += count);
    }
    answers.sort_unstable_by_key(|&(at, _)| at);
    let places = arrow::array::UInt64Array::from_iter_values(answers.iter().map(|&(at, _)| at as u64));
    let taken = arrow::compute::take_record_batch(&requests, &places)?;
    let kept = |name: &str| taken.column_by_name(name).cloned().with_context(|| format!("no column {name}"));
    let translations: ArrayRef = Arc::new(StringArray::from_iter_values(answers.iter().map(|&(_, text)| text)));
    let (translated, recovered) = (answers.len() - recovered.len(), recovered.len());
    let new = RecordBatch::try_from_iter([
        ("name", kept("name")?),
        ("rows", kept("rows")?),
        ("row", kept("row")?),
        ("key", kept("key")?),
        ("language", kept("language")?),
        ("translator", kept("translator")?),
        ("text", translations),
        ("caption", kept("text")?),
    ])?;
    let is_new = new.num_rows() > 0;
    // The table's own buffers are free for the next one, with what they hold
    for sender in senders.iter_mut() {
        sender.texts.clear();
        sender.answers.clear();
        sender.failures.clear();
        sender.journal = None;
        (sender.read_tokens, sender.written_tokens) = (0, 0);
    }
    let whole = match &earlier {
        Some(earlier) => arrow::compute::concat_batches(&new.schema(), [earlier, &new])?,
        None => new,
    };
    if is_new {
        // Written beside the table and moved over it, so a reader never sees half of one
        let partial = finished.with_extension("partial");
        let mut writer = parquet_and_tar_shards::writer(File::create(&partial)?, whole.schema(), whole.num_rows())?;
        writer.write(&whole)?;
        writer.close()?;
        fs::rename(&partial, finished)?;
    }
    // The journals of this run and of a stopped one, whose answers the table now holds
    let (written, _) = read_journals(finished)?;
    journals.iter().chain(&written).try_for_each(|journal| match fs::remove_file(journal) {
        Err(error) if error.kind() != std::io::ErrorKind::NotFound => Err(error),
        _ => Ok(()),
    })?;
    println!(
        "{}\t{} to send\t{} translated\t{recovered} from a stopped run\t{} answered before\t{} tokens read\t{} written\tfailed {failures:?}",
        table.display(),
        mine.len(),
        translated,
        answered.len(),
        tokens[0],
        tokens[1]
    );
    Ok(money_held)
}

fn send(arguments: &SendArguments, address: &str, key: &str) -> Result<()> {
    ensure!(
        TRANSLATORS.iter().any(|(name, _)| *name == arguments.translator),
        "no translator {}",
        arguments.translator
    );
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
    let address = format!("{}/chat/completions", address.trim_end_matches('/'));
    let mut pool = worker_pools_and_footprint::spawn(Some(arguments.calls))?;
    let agent = || ureq::Agent::config_builder().timeout_global(Some(Duration::from_secs(600))).build().new_agent();
    let mut senders: Vec<Sender> = (0..pool.threads_count())
        .map(|number| Sender {
            number,
            agent: agent(),
            authorization: if key.is_empty() { String::new() } else { format!("Bearer {key}") },
            prompt: String::new(),
            body: Vec::new(),
            answer: Vec::new(),
            texts: String::new(),
            answers: Vec::new(),
            journal: None,
            read_tokens: 0,
            written_tokens: 0,
            billed: 0,
            held: 0,
            is_out_of_funds: false,
            failures: BTreeMap::new(),
        })
        .collect();
    let mut purse = Purse::new(arguments);
    let mut money_held = true;
    for table in &tables {
        // The folder and the file of a table name it, as `00003/captions-00.parquet`
        let name: PathBuf = table.components().rev().take(2).collect::<Vec<_>>().into_iter().rev().collect();
        let finished = arguments.output.join(name);
        money_held = send_table(table, &finished, &address, arguments, &mut purse, &mut pool, &mut senders)?;
        if !money_held {
            break;
        }
    }
    println!(
        "{:.4} dollars billed, {:.4} more held as spent for calls without an answer, of {} at most",
        (purse.spent - purse.held_as_spent) as f64 / 1e12,
        purse.held_as_spent as f64 / 1e12,
        arguments.most_dollars
    );
    ensure!(
        money_held,
        "the run stopped for money: the host refused for lack of funds, or the next call could have passed the most"
    );
    Ok(())
}

fn main() -> Result<()> {
    let rules = Rules::new()?;
    match Arguments::parse().verb {
        Verb::Request(arguments) => request(&arguments, &rules),
        Verb::WriteBack(arguments) => write_back(&arguments),
        Verb::Send(arguments) => {
            let address = std::env::var("TRANSLATION_HOST_ADDRESS").context("TRANSLATION_HOST_ADDRESS is not set")?;
            send(&arguments, &address, &std::env::var("TRANSLATION_HOST_KEY").unwrap_or_default())
        }
    }
}

#[cfg(test)]
mod tests {
    use std::io::{BufRead, BufReader};
    use std::sync::mpsc;

    use arrow::array::{FixedSizeBinaryArray, ListBuilder, StringBuilder};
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
        let described = lists(&[&[&"é".repeat(400)], &[]]);
        let shard = |key| {
            vec![
                ("key", key),
                ("original_caption_english", originals.clone()),
                ("qwen35_caption_english", described.clone()),
            ]
        };
        write(&folder.path().join(name), shard(digests(&[[1; 32], [2; 32]])));
        write(&folder.path().join(old), shard(Arc::new(StringArray::from(vec!["0123456789abcdef"; 2]))));
        let list = folder.path().join("list.parquet");
        let (shards, rows): (ArrayRef, ArrayRef) =
            (Arc::new(StringArray::from(vec![name; 4])), Arc::new(Int64Array::from(vec![0, 0, 1, 7])));
        let steps: ArrayRef = Arc::new(Int64Array::from(vec![5, 3, 1, 2]));
        let keys = digests(&[[1; 32], [1; 32], [9; 32], [7; 32]]);
        write(&list, vec![("shard", shards), ("row", rows), ("key", keys), ("first_step", steps)]);

        let (rules, listed) = (Rules::new().unwrap(), read_list(&list).unwrap());
        let routes = LanguageRoutes::new();
        let (columns, drawn) = (routes.columns(), RequestedLanguages::Drawn { without: LanguageSet::default() });
        let shard = read_shard(folder.path(), name, &listed[name], &columns, &routes, &drawn, &rules).unwrap();
        let requests =
            shard.requests.iter().map(|request| (request.step, request.row, shard.keys.get(request.key).bytes));
        assert_eq!(requests.collect::<Vec<_>>(), [(3, 0, &[1; 32][..]); LANGUAGES_IN_ROW]);
        assert_eq!(shard.texts, ["A dog runs along the beach"]);
        assert_eq!(shard.contexts, ["é".repeat(300)]);
        let counts = ["rows to translate", "rows whose key differs from the list's", "rows not found"];
        assert_eq!(counts.map(|kind| shard.counts[kind]), [1, 1, 1]);
        let mut old_row = Keys::default();
        old_row.push(KeyForm::Text, b"0123456789abcdef");
        let old_list = HashMap::from([(0, Listed { step: 0, key: old_row.get(0).owned() })]);
        assert!(read_shard(folder.path(), old, &old_list, &columns, &routes, &drawn, &rules).is_err());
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
                ("language", texts(&["cs", "zh", "da", "ja"])),
                ("text", texts(&["Pes", "本文狗", "Un chat", "コップ"])),
                ("translator", texts(&["translategemma-27b", "translategemma-27b", "translategemma-27b", "hy-mt3-7b"])),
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
            (vec!["translategemma27b".to_string(), "hymt3_7b".into()], vec!["cs".to_string(), "ja".into()])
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
            refused.len() == 1 && refused[0].contains(&format!("\t{shard}\t1\tda\tthe row has the key")),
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
        let arguments = write_back_fixture(folder.path(), (0, "cs"));
        let error = write_back(&arguments).unwrap_err().to_string();
        assert!(error.contains("taken out before they were translated"), "{error}");
        assert!(!arguments.output.exists());
    }

    fn set_of(codes: &[&str]) -> LanguageSet {
        let set = LanguageSet::of_tags(codes.iter().copied());
        assert_eq!(set.len(), codes.len());
        set
    }

    #[test]
    fn a_row_gets_its_old_languages_again_and_new_ones_up_to_two() {
        let routes = LanguageRoutes::new();
        let drawn = RequestedLanguages::Drawn { without: set_of(&["da"]) };
        let missing =
            |held: &[&str], settled: &[&str]| missing_languages(b"a", set_of(held), set_of(settled), &routes, &drawn);
        // French from an old translator is asked again, and with Czech settled nothing is drawn
        assert_eq!(missing(&["cs", "fr"], &["cs"]), set_of(&["fr"]));
        let topped = missing(&["fr"], &[]);
        assert!(topped.len() == 2 && topped.contains(language_place("fr").unwrap()));
        // Maori has no translator and Armenian is native: both count, and neither is asked
        assert!(missing(&["mi"], &["hy"]).is_empty());
        assert!(missing(&["cs", "fr"], &["cs", "fr"]).is_empty());
        let each = RequestedLanguages::Each(set_of(&["hy", "ka", "mi"]));
        assert_eq!(missing_languages(b"a", set_of(&["ka"]), set_of(&["hy"]), &routes, &each), set_of(&["ka"]));
    }

    #[test]
    fn languages_are_drawn_by_weight_from_the_key_alone() {
        let all = LanguageSet::of_tags(LANGUAGES.iter().map(|language| language.code));
        assert_eq!(draw(b"a", 2, all), draw(b"a", 2, all));
        assert_eq!((draw(b"a", 2, all).len(), draw(b"a", 5, all).len(), draw(b"a", 0, all).len()), (2, 2, 0));
        let count =
            |code| (0..20_000).filter(|at| draw(at.to_string().as_bytes(), 1, all) == set_of(&[code])).count() as f64;
        let ratio = count("bn") / count("de");
        assert!((1.6..2.4).contains(&ratio), "{ratio}");
    }

    #[test]
    fn a_recording_named_by_its_item_is_requested_and_written_back() {
        let folder = tempfile::tempdir().unwrap();
        let name = "sounds/v4/train/all-00000.parquet";
        let items: ArrayRef = Arc::new(FixedSizeBinaryArray::try_from_iter([[4u8; 16], [5; 16]].iter()).unwrap());
        let audio: ArrayRef = Arc::new(StringArray::from(vec!["wave"; 2]));
        let captions = texts(&["A car passes on a wet road", "Rain falls on a tin roof"]);
        write(&folder.path().join(name), vec![("item", items.clone()), ("caption", captions), ("audio", audio)]);
        let list = folder.path().join("list.parquet");
        let rows: ArrayRef = Arc::new(Int64Array::from(vec![0, 1]));
        let steps: ArrayRef = Arc::new(Int64Array::from(vec![1, 2]));
        write(&list, vec![("shard", texts(&[name; 2])), ("row", rows), ("item", items), ("first_step", steps)]);

        let (rules, listed, routes) = (Rules::new().unwrap(), read_list(&list).unwrap(), LanguageRoutes::new());
        let each = RequestedLanguages::Each(set_of(&["hy"]));
        let shard = read_shard(folder.path(), name, &listed[name], &routes.columns(), &routes, &each, &rules).unwrap();
        assert_eq!(shard.texts, ["A car passes on a wet road", "Rain falls on a tin roof"]);
        let requests: Vec<_> = shard.requests.iter().map(|request| (&shard, request)).collect();
        let table = folder.path().join("requests/00000/captions-00.parquet");
        write_table(&table, &requests).unwrap();

        // The translator's table: the requests' own columns, with a text of the other row's item
        let asked = read(&table, &["name", "rows", "row", "key", "language", "translator"]).unwrap().remove(0);
        assert_eq!(asked.column_by_name("translator").unwrap().as_string::<i32>().value(0), "deepseek-v4.1-flash");
        let wrong: ArrayRef = Arc::new(BinaryArray::from_iter_values([&[4u8; 16][..], &[4; 16]]));
        let mut columns: Vec<(&str, ArrayRef)> = vec![("text", texts(&["meqena", "andzrev"])), ("key", wrong)];
        for name in ["name", "rows", "row", "language", "translator"] {
            columns.push((name, asked.column_by_name(name).unwrap().clone()));
        }
        write(&folder.path().join("ready/first/sounds/done-00000.parquet"), columns);
        let arguments = WriteBackArguments {
            tables: vec![folder.path().join("ready/first/*/*.parquet").display().to_string()],
            root: folder.path().to_path_buf(),
            leave_out: Vec::new(),
            skipped: Vec::new(),
            remove: Vec::new(),
            stored: Vec::new(),
            output: folder.path().join("lists"),
            threads: None,
        };
        write_back(&arguments).unwrap();
        let added = read(&arguments.output.join("new-captions-first.parquet"), &["row", "key", "model"]).unwrap();
        let added = arrow::compute::concat_batches(&added[0].schema(), &added).unwrap();
        assert_eq!(added.column_by_name("row").unwrap().as_primitive::<Int64Type>().values().to_vec(), [0]);
        assert_eq!(added.column_by_name("key").unwrap().as_string::<i32>().value(0), "row 0");
        assert_eq!(added.column_by_name("model").unwrap().as_string::<i32>().value(0), "deepseekv41flash");
        let refused = fs::read_to_string(arguments.output.join("new-captions-first.refused.tsv")).unwrap();
        assert!(refused.contains("the row has the key 0505"), "{refused}");
    }

    /// A host on this machine that reports each prompt and answers the first `answers` of them with
    /// the caption in capitals and the effort it was told, billing 10 tokens read and 20 written.
    /// It cuts off an answer of more letters than the tokens allowed, and refuses the later ones
    /// with the status `refusal`, or hangs up on them without one.
    fn stub_host(answers: usize, refusal: Option<&'static str>) -> (String, mpsc::Receiver<String>) {
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let address = format!("http://{}/v1", listener.local_addr().unwrap());
        let (report, prompts) = mpsc::channel();
        std::thread::spawn(move || {
            for (call, stream) in listener.incoming().enumerate() {
                let mut reader = BufReader::new(stream.unwrap());
                let (mut line, mut length) = (String::new(), 0);
                while reader.read_line(&mut line).unwrap() > 2 {
                    if let Some(value) = line.to_ascii_lowercase().strip_prefix("content-length:") {
                        length = value.trim().parse().unwrap();
                    }
                    line.clear();
                }
                let mut body = vec![0; length];
                reader.read_exact(&mut body).unwrap();
                let asked: serde_json::Value = serde_json::from_slice(&body).unwrap();
                let prompt = asked["messages"][0]["content"].as_str().unwrap().to_string();
                let effort =
                    asked["reasoning_effort"].as_str().map(|effort| format!(" [{effort}]")).unwrap_or_default();
                let caption = prompt.rsplit("\n\n").next().unwrap().to_uppercase() + &effort;
                report.send(prompt).unwrap();
                let (status, answer) = if call < answers {
                    let usage = serde_json::json!({"prompt_tokens": 10, "completion_tokens": 20});
                    let most = asked["max_tokens"].as_u64().unwrap() as usize;
                    let finish_reason = if caption.len() > most { "length" } else { "stop" };
                    let message = serde_json::json!({"content": &caption[..caption.len().min(most)]});
                    let choice = serde_json::json!({"message": message, "finish_reason": finish_reason});
                    ("200 OK", serde_json::json!({"choices": [choice], "usage": usage}))
                } else {
                    let Some(refusal) = refusal else { continue };
                    (refusal, serde_json::json!({"error": "no funds"}))
                };
                let answer = answer.to_string();
                let head = format!(
                    "HTTP/1.1 {status}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                    answer.len()
                );
                reader.get_mut().write_all(head.as_bytes()).unwrap();
                reader.get_mut().write_all(answer.as_bytes()).unwrap();
            }
        });
        (address, prompts)
    }

    /// A table of four requests, three of them for the translator `deepseek-v4.1-flash`.
    fn requests_fixture(folder: &Path, context: &str) -> SendArguments {
        let table = folder.join("tables/00000/captions-00.parquet");
        let keys: ArrayRef = Arc::new(BinaryArray::from_iter_values([[1u8; 32]; 4]));
        write(
            &table,
            vec![
                ("name", texts(&["secret-set/v4/train/all-00000.parquet"; 4])),
                ("rows", Arc::new(Int64Array::from(vec![9; 4]))),
                ("row", Arc::new(Int64Array::from(vec![0, 1, 2, 3]))),
                ("key", keys),
                ("language", texts(&["hy", "hy", "ka", "fr"])),
                (
                    "translator",
                    texts(&["deepseek-v4.1-flash", "deepseek-v4.1-flash", "deepseek-v4.1-flash", "translategemma-27b"]),
                ),
                ("text", texts(&["a dog", "a cat", "a cup", "a hat"])),
                ("reasoning", texts(&["as served", "off", "off", "off"])),
                ("context", texts(&[context, "", "", ""])),
            ],
        );
        SendArguments {
            tables: vec![folder.join("tables/*/*.parquet").display().to_string()],
            translator: "deepseek-v4.1-flash".into(),
            model: "a-model".into(),
            no_reasoning_effort: "none".into(),
            dollars_a_million: vec![1.0, 2.0],
            most_dollars: 1.0,
            most_tokens_written: 100,
            calls: NonZeroUsize::new(1).unwrap(),
            output: folder.join("ready/first"),
        }
    }

    fn finished_texts(arguments: &SendArguments) -> Vec<(i64, String)> {
        let batches = read(&arguments.output.join("00000/captions-00.parquet"), &["row", "text", "caption"]).unwrap();
        let batch = arrow::compute::concat_batches(&batches[0].schema(), &batches).unwrap();
        let rows = batch.column_by_name("row").unwrap().as_primitive::<Int64Type>();
        let texts = batch.column_by_name("text").unwrap().as_string::<i32>();
        let mut found: Vec<_> = (0..batch.num_rows()).map(|at| (rows.value(at), texts.value(at).to_string())).collect();
        found.sort();
        found
    }

    #[test]
    fn a_refusal_for_lack_of_funds_stops_the_run_and_a_rerun_pays_for_no_answer_twice() {
        let folder = tempfile::tempdir().unwrap();
        let arguments = requests_fixture(folder.path(), "A brown dog on sand.");
        let (address, prompts) = stub_host(2, Some("402 Payment Required"));
        assert!(send(&arguments, &address, "a-key").is_err());
        let paid = finished_texts(&arguments);
        let prompts: Vec<String> = prompts.try_iter().collect();
        assert_eq!((paid.len(), prompts.len()), (2, 3));
        // Only the caption, its context and the instruction go out
        let first = prompts.iter().find(|prompt| prompt.ends_with("a dog")).unwrap();
        let told = "The picture is described as: A brown dog on sand.\nTranslate only the following caption of it into \
                    Armenian, and output only the translation:\n\na dog";
        assert_eq!(first, told);

        let (address, prompts) = stub_host(usize::MAX, None);
        send(&arguments, &address, "").unwrap();
        let all = [(0, "A DOG".to_string()), (1, "A CAT [none]".into()), (2, "A CUP [none]".into())];
        assert_eq!((finished_texts(&arguments), prompts.try_iter().count()), (all.to_vec(), 1));
        assert!(paid.iter().all(|answer| all.contains(answer)));
        send(&arguments, &address, "").unwrap();
        assert_eq!(prompts.try_iter().count(), 0);
    }

    #[test]
    fn an_answer_is_on_the_disk_as_it_arrives_and_a_stopped_run_pays_for_it_once() {
        let folder = tempfile::tempdir().unwrap();
        let arguments = requests_fixture(folder.path(), "");
        // A run that was stopped after its first answer leaves that answer in a journal, with the
        // start of a line it was writing, and no finished table
        let finished = arguments.output.join("00000/captions-00.parquet");
        fs::create_dir_all(finished.parent().unwrap()).unwrap();
        let journal = finished.with_extension("journal-0");
        fs::write(&journal, "1\tA CAT PAID FOR\n2\tA CU").unwrap();
        let (address, prompts) = stub_host(usize::MAX, None);
        send(&arguments, &address, "").unwrap();
        assert_eq!(prompts.try_iter().count(), 2);
        let all = [(0, "A DOG".to_string()), (1, "A CAT PAID FOR".into()), (2, "A CUP [none]".into())];
        assert_eq!(finished_texts(&arguments), all);
        assert!(!journal.exists());

        // And a run writes that journal itself, before its next call goes out
        let folder = tempfile::tempdir().unwrap();
        let arguments = requests_fixture(folder.path(), "");
        let journal = arguments.output.join("00000/captions-00.journal-0");
        let (address, prompts) = stub_host(1, Some("402 Payment Required"));
        assert!(send(&SendArguments { most_tokens_written: 100, ..arguments }, &address, "").is_err());
        assert_eq!(prompts.try_iter().count(), 2);
        assert!(!journal.exists());
        let mut sender = Sender {
            number: 0,
            agent: ureq::Agent::new_with_defaults(),
            authorization: String::new(),
            prompt: String::new(),
            body: Vec::new(),
            answer: Vec::new(),
            texts: "kept".into(),
            answers: Vec::new(),
            journal: None,
            read_tokens: 0,
            written_tokens: 0,
            billed: 0,
            held: 0,
            is_out_of_funds: false,
            failures: BTreeMap::new(),
        };
        sender.keep_answer(&journal.with_extension("parquet"), 7, 0..4).unwrap();
        assert_eq!(fs::read_to_string(&journal).unwrap(), "7\tkept\n");
    }

    #[test]
    fn an_answer_cut_off_is_billed_and_asked_for_again_by_a_rerun() {
        let folder = tempfile::tempdir().unwrap();
        // A call is admitted at 0.000372 dollars, four attempts of 83 bytes read and 5 tokens
        // written, and billed 0.00005, so a third is made only if the second, cut off, were free
        let arguments =
            SendArguments { most_dollars: 0.00046, most_tokens_written: 5, ..requests_fixture(folder.path(), "") };
        let (address, prompts) = stub_host(usize::MAX, None);
        assert!(send(&arguments, &address, "").is_err());
        assert_eq!((finished_texts(&arguments), prompts.try_iter().count()), (vec![(0, "A DOG".into())], 2));
        send(&SendArguments { most_dollars: 1.0, most_tokens_written: 100, ..arguments }, &address, "").unwrap();
        assert_eq!(prompts.try_iter().count(), 2);
    }

    #[test]
    fn attempts_without_an_answer_cannot_pass_the_most_dollars() {
        // A gateway's failure may follow an answer that was billed, as a lost connection may
        for refusal in [None, Some("502 Bad Gateway")] {
            let folder = tempfile::tempdir().unwrap();
            // An attempt may cost 0.000283 dollars, its prompt's 83 bytes read and 100 tokens
            // written, so the four attempts of two calls fit, and the third call is never made
            let calls = NonZeroUsize::new(3).unwrap();
            let arguments = SendArguments { most_dollars: 0.0024, calls, ..requests_fixture(folder.path(), "") };
            let (address, prompts) = stub_host(0, refusal);
            assert!(send(&arguments, &address, "").is_err());
            assert_eq!(prompts.try_iter().count(), 8);
        }
    }

    #[test]
    fn rounds_go_on_with_what_the_answers_left_until_the_next_call_could_pass_the_most() {
        let folder = tempfile::tempdir().unwrap();
        // A call is admitted at 0.001132 dollars, four attempts, and billed 0.00005: one fits at a
        // time, and after two of them the 0.0011 left admit no third
        let calls = NonZeroUsize::new(3).unwrap();
        let arguments = SendArguments { most_dollars: 0.0012, calls, ..requests_fixture(folder.path(), "") };
        let (address, prompts) = stub_host(usize::MAX, None);
        assert!(send(&arguments, &address, "").is_err());
        assert_eq!((prompts.try_iter().count(), finished_texts(&arguments).len()), (2, 2));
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
        let listed = |captions: &[&str]| {
            let mut texts = Vec::new();
            rules.listed_caption_texts(captions, &mut texts);
            texts
        };
        assert_eq!(listed(&[&long]), ["Two men in an elevator."]);
        assert_eq!(listed(&[&long, "A man sits down.", "A man sits down."]), ["A man sits down."]);
    }

    #[test]
    fn a_row_without_a_usable_caption_says_why() {
        let rules = Rules::new().unwrap();
        assert_eq!(rules.why_unusable(&[], false), "no English caption");
        assert_eq!(rules.why_unusable(&["Figurine by <PERSON>"], false), "an address, a file name or markup");
        assert_eq!(rules.why_unusable(&["Deutsch: Ein Hafen"], true), "not English");
    }
}
