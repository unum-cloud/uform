//! Asks a captioner, a model that describes pictures, video clips and sound recordings, about
//! listed rows, and turns its answers into the lists that `rewrite_bucket_shards write` appends.
//!
//! `request-captions` writes the media of the rows and a batch file that asks for a description, a
//! caption and six altered captions of each. `request-checks` writes the batch file of the second
//! call, which looks again at each description and judges candidate wrong captions. `write-back`
//! holds every answer against its row and writes the new columns, and nothing to the store.
//! `write-captions` writes them from the first call alone, where no second call is made.
//!
//! Each verb writes what a host is sent into `upload`, and its record of rows beside that folder.
//!
//! File: scripts/tools/caption_media_and_check_negatives.rs
//! Author: Ash Vardanian
//! Date: December 30, 2026

use std::borrow::Cow;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::ffi::OsStr;
use std::fmt::Write as _;
use std::fs::{self, File};
use std::io::{BufRead, BufReader, BufWriter, Write as _};
use std::num::NonZeroUsize;
use std::ops::Range;
use std::os::unix::fs::FileExt;
use std::path::{Component, Path, PathBuf};
use std::sync::Arc;

use anyhow::{Context, Result, bail, ensure};
use arrow::array::{
    Array, ArrayRef, AsArray, Int32Array, Int32Builder, Int64Builder, ListArray, ListBuilder, RecordBatch, StringArray,
    StringBuilder, UInt8Array, UInt8Builder,
};
use arrow::compute::{cast, concat_batches};
use arrow::datatypes::{DataType, Int32Type, Int64Type, UInt8Type};
use clap::{Args, Parser, Subcommand, ValueEnum};
use corpus_tools::library::row_keys_and_fingerprints::{FILMS, PICTURES, fingerprint_rows};
use corpus_tools::library::{parquet_and_tar_shards, worker_pools_and_footprint};
use parquet::arrow::ProjectionMask;
use parquet::arrow::arrow_reader::{ParquetRecordBatchReaderBuilder, RowSelection};
use serde::Deserialize;
use stringzilla as sz;

const SEED: u64 = 20_261_230;

/// Sets whose media may leave our machines, to be processed in any region, since the model answers
/// in `global` alone. Crime and violence sets are never added.
const SENT_OUTSIDE: [&str; 15] = [
    "audiocaps",
    "cc12m",
    "charades",
    "clotho",
    "coco-captions",
    "datacomp-small",
    "didemo",
    "inaturalist",
    "laion-cc3m",
    "msr-vtt",
    "open-images",
    "openfoodfacts",
    "pop-memoire",
    "redcaps",
    "wit",
];

/// The altered captions a first call is asked for: they are the wrong captions that public
/// models and ours confuse most with the right one.
const ALTERED_CAPTIONS: usize = 6;

/// The longest description, in bytes of UTF-8.
const LONGEST_DESCRIPTION: usize = 4096;

/// What an answer may wrap a part's name or a verdict line in.
const MARKDOWN_MARKS: [char; 9] = ['*', '-', '–', '—', '#', '`', ':', ' ', '\t'];

/// The types of media by the bytes they start with, after `skipped` bytes.
const MEDIA_TYPES: [(usize, &[u8], &str); 9] = [
    (0, b"\xFF\xD8\xFF", "image/jpeg"),
    (0, b"\x89PNG", "image/png"),
    (8, b"WEBP", "image/webp"),
    (4, b"ftyp", "video/mp4"),
    (0, b"\x1A\x45\xDF\xA3", "video/webm"),
    (8, b"WAVE", "audio/wav"),
    (0, b"fLaC", "audio/flac"),
    (0, b"ID3", "audio/mpeg"),
    (0, b"OggS", "audio/ogg"),
];

/// The columns of an earlier model's wrong captions, whose element 1 is a sentence.
const EARLIER_ANTICAPTIONS: [(&str, StatementOrigins); 2] = [
    ("qwen35_anticaption_english", StatementOrigins::EARLIER_ENGLISH_ANTICAPTION),
    ("qwen35_anticaption_chinese", StatementOrigins::EARLIER_CHINESE_ANTICAPTION),
];

/// The columns of the captions a dataset came with: one text, or a list of them.
const SOURCE_CAPTIONS: [&str; 3] = ["caption", "captions", "original_caption_english"];

/// The most source captions of a row that a check judges.
const SOURCE_CAPTIONS_JUDGED: usize = 5;

/// The first call: a description, a caption and two altered captions of one item.
const CAPTION_REQUEST: &str = "You are given one {prompt_word}.
Report {perceivable_content}.
DESCRIPTION: the most important first, as long as the {prompt_word} deserves: about 50 words for a plain one, about 200 for a dense one, never over 4,000 bytes.
CAPTION: one sentence of 20 to 25 words that a person would type to find this {prompt_word}.
ALTERED: six copies of the caption, one a line, each with exactly one detail changed so that it is false for this {prompt_word} and would be true of a similar one: {alterable_details}.
State only what you perceive. Do not say what is absent, do not name real people, and do not guess a place, a date, a purpose or a feeling.
Answer with the three parts in this order, each starting with its name and a colon.";

/// The second call: another look at the description, and a verdict on every candidate statement.
/// The description, a line that names the statements, and the statements follow it.
const CHECK_REQUEST: &str = "You are given one {prompt_word}, a description of it that somebody else wrote, and numbered statements.
It carries {perceivable_content}.
Strike from the description every statement that the {prompt_word} does not confirm, correct one only where the {prompt_word} plainly shows what is right, and add nothing.
Then judge each numbered statement against the {prompt_word} alone, not against the description: TRUE if the {prompt_word} confirms all of it, FALSE if the {prompt_word} contradicts a detail of it, UNSURE otherwise.
DESCRIPTION: the corrected description.
VERDICTS: one line a statement: its number, a colon, the verdict, and after FALSE a dash and the detail the {prompt_word} shows instead, as \"3: FALSE - the hydrant is red\".
Answer with the two parts in this order, each starting with its name and a colon.

The description:
";

/// What a captioner is given, in the words of `RowKind`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum CaptionedMedia {
    Picture,
    /// A clip of a film. Every clip of `v4` is silent, and the prompt says so.
    Film,
    Recording,
}

impl CaptionedMedia {
    const ALL: [Self; 3] = [Self::Picture, Self::Film, Self::Recording];

    /// The kind that a type of media, as `image/jpeg`, is.
    fn of(mime_type: &str) -> Self {
        match mime_type.split_once('/') {
            Some(("image", _)) => Self::Picture,
            Some(("video", _)) => Self::Film,
            _ => Self::Recording,
        }
    }

    /// The word for it in a prompt.
    fn prompt_word(self) -> &'static str {
        match self {
            Self::Picture => "picture",
            Self::Film => "video clip",
            Self::Recording => "sound recording",
        }
    }

    /// What it carries, which is all a captioner may report.
    fn perceivable_content(self) -> &'static str {
        match self {
            Self::Picture => {
                "what is visible: things and people, what they do, where each stands relative to the others, \
                 colours, counts, materials and textures, readable text, the setting"
            }
            Self::Film => {
                "what is visible, in the order it happens: things and people, what they do, where each stands \
                 relative to the others, colours, counts, readable text, the setting, how the camera moves. It has \
                 no sound track"
            }
            Self::Recording => {
                "what is audible, in the order it happens: the sources of sound, which of them overlap, speech and \
                 its language, music only where it plays, the room or place as it sounds. Nothing visible is known"
            }
        }
    }

    /// The details one of which an altered caption changes.
    fn alterable_details(self) -> &'static str {
        match self {
            Self::Picture | Self::Film => {
                "a count, a colour, an action, the order of two events, a written word, or which thing is left of, \
                 above, behind or inside which"
            }
            Self::Recording => {
                "a source of sound, the order of two sounds, a spoken word, or how many times a sound occurs"
            }
        }
    }

    /// The most tokens it costs as input: a picture at high detail, 30 frames of a clip at high
    /// detail, 30 seconds of sound.
    fn input_tokens_bound(self) -> u64 {
        match self {
            Self::Picture => 1_120,
            Self::Film => 30 * 280,
            Self::Recording => 30 * 25,
        }
    }

    /// A request with its words filled in.
    fn fill(self, request: &str) -> String {
        request
            .replace("{prompt_word}", self.prompt_word())
            .replace("{perceivable_content}", self.perceivable_content())
            .replace("{alterable_details}", self.alterable_details())
    }
}

/// A model that describes media.
#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum)]
enum Captioner {
    Gemini4Hydrogen,
    Glimmer15,
    Qwen4,
}

/// The form of a line of a batch file, and of the answer to it.
#[derive(Clone, Copy, PartialEq, Eq)]
enum BatchRequestFormat {
    /// Google Cloud's batch inference, a `request` of `contents` and `generationConfig`, answered
    /// by a line that repeats the request beside `response.candidates[0].content.parts`.
    GoogleCloud,
    /// The batch form of chat completions, which the local server's batch runner reads:
    /// `{"custom_id": ..., "method": "POST", "url": "/v1/chat/completions", "body": {...}}`,
    /// answered by a line with `custom_id` and `response.body.choices[0].message.content`.
    ChatCompletions,
}

/// How much a captioner thinks before it answers.
#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum)]
enum ThinkingLevel {
    None,
    Low,
    Medium,
}

impl ThinkingLevel {
    /// The most tokens an answer may take with its thinking, which bounds a request's price: the
    /// pilot's longest answer at `Medium` took 5,903.
    fn output_tokens_limit(self) -> u32 {
        match self {
            Self::None | Self::Low => 2_500,
            Self::Medium => 8_000,
        }
    }

    /// The level as Google Cloud names it.
    fn google_cloud_name(self) -> &'static str {
        match self {
            Self::None | Self::Low => "LOW",
            Self::Medium => "MEDIUM",
        }
    }

    /// The field of a chat completion that sets it, with the comma that follows.
    fn chat_completions_field(self) -> &'static str {
        match self {
            Self::None => r#""chat_template_kwargs":{"enable_thinking":false},"#,
            Self::Low => r#""reasoning_effort":"low","#,
            Self::Medium => r#""reasoning_effort":"medium","#,
        }
    }
}

impl Captioner {
    /// The captioner of a name that a record holds.
    fn named(name: &str) -> Result<Self> {
        Self::from_str(name, true).map_err(|error| anyhow::anyhow!("{name} is no captioner: {error}"))
    }

    /// Its name in a record and on the command line.
    fn name(self) -> &'static str {
        match self {
            Self::Gemini4Hydrogen => "gemini4-hydrogen",
            Self::Glimmer15 => "glimmer15",
            Self::Qwen4 => "qwen4",
        }
    }

    /// What its columns start with, as `gemini4hydrogen_caption_english`.
    fn column_prefix(self) -> &'static str {
        match self {
            Self::Gemini4Hydrogen => "gemini4hydrogen",
            Self::Glimmer15 => "glimmer15",
            Self::Qwen4 => "qwen4",
        }
    }

    /// Its name at its host.
    fn model(self) -> &'static str {
        match self {
            Self::Gemini4Hydrogen => "gemini-4-hydrogen",
            Self::Glimmer15 => "muse-glimmer-1.5-30b-nvfp4",
            Self::Qwen4 => "qwen4-35b-a3b",
        }
    }

    fn batch_request_format(self) -> BatchRequestFormat {
        match self {
            Self::Gemini4Hydrogen => BatchRequestFormat::GoogleCloud,
            Self::Glimmer15 | Self::Qwen4 => BatchRequestFormat::ChatCompletions,
        }
    }

    /// Whether it runs on our own cards, and so may be given any set.
    fn runs_on_own_cards(self) -> bool {
        matches!(self, Self::Glimmer15 | Self::Qwen4)
    }

    /// What the media prefix has to start with, so the media lies where the captioner runs.
    fn media_scheme(self) -> &'static str {
        if self.runs_on_own_cards() { "file://" } else { "gs://" }
    }

    /// Whether it takes that kind of media: the two local captioners take no recordings.
    fn describes(self, media: CaptionedMedia) -> bool {
        self == Self::Gemini4Hydrogen || media != CaptionedMedia::Recording
    }

    /// Its batch price in dollars per million tokens, in and out; nothing on our own cards.
    fn dollars_per_million_tokens(self) -> (f64, f64) {
        if self.runs_on_own_cards() { (0.0, 0.0) } else { (0.75, 3.75) }
    }

    /// The most a batch can cost: every request with its input as counted and its output at the
    /// limit.
    fn worst_price(self, input_tokens: u64, requests: u64, thinking: ThinkingLevel) -> f64 {
        let (input_price, output_price) = self.dollars_per_million_tokens();
        let output_tokens = requests * u64::from(thinking.output_tokens_limit());
        (input_tokens as f64 * input_price + output_tokens as f64 * output_price) / 1e6
    }

    /// The levels it accepts, the least first; the first is the default.
    fn thinking_levels(self) -> &'static [ThinkingLevel] {
        match self {
            Self::Gemini4Hydrogen => &[ThinkingLevel::Low, ThinkingLevel::Medium],
            Self::Glimmer15 => &[ThinkingLevel::Low],
            Self::Qwen4 => &[ThinkingLevel::None],
        }
    }

    /// The level asked for, or the least it accepts.
    fn thinking(self, asked: Option<ThinkingLevel>) -> Result<ThinkingLevel> {
        let thinking = asked.unwrap_or(self.thinking_levels()[0]);
        ensure!(self.thinking_levels().contains(&thinking), "{} does not think at that level", self.model());
        Ok(thinking)
    }
}

#[derive(Parser)]
#[command(about = "Asks a captioner about listed rows and turns its answers into new columns")]
struct Arguments {
    #[command(subcommand)]
    verb: Verb,
    /// Workers, each on one shard at a time; by default every core the process may run on
    #[arg(long, global = true)]
    threads: Option<NonZeroUsize>,
}

#[derive(Subcommand)]
enum Verb {
    /// Writes the media of listed rows, and the batch file that asks for their captions.
    RequestCaptions(RequestCaptionsArguments),
    /// Writes the batch file of the second call, from the answers of the first.
    RequestChecks(RequestChecksArguments),
    /// Turns the answers of the second call into a list of new columns, and writes nothing to the
    /// store.
    WriteBack(WriteBackArguments),
    /// Turns the answers of the first call alone into a list of new columns, where no second call
    /// is made: the wrong captions are the altered captions and the partners' captions, unjudged.
    WriteCaptions(WriteCaptionsArguments),
}

#[derive(Args)]
struct RequestCaptionsArguments {
    /// The rows: a Parquet file with the columns `shard` and `row`; and where the shards do not
    /// hold partners yet, `partner_rows` and, for partners in other shards, `partner_shards`
    rows: PathBuf,
    /// A folder laid out like the bucket, such as its mount, which is only read
    #[arg(long)]
    root: PathBuf,
    #[arg(long, value_enum)]
    captioner: Captioner,
    /// By default the least the captioner accepts
    #[arg(long, value_enum)]
    thinking: Option<ThinkingLevel>,
    /// Where the captioner will find what `upload` holds: `gs://<bucket>/<folder>` at Google Cloud,
    /// `file://<folder>` on our own cards
    #[arg(long)]
    media_prefix: String,
    /// Gets `upload`, with the media files and `captions.jsonl`, and `requests.parquet`
    #[arg(long)]
    output: PathBuf,
    /// What is left of the sum approved for an outside service; a batch that could cost more is
    /// refused
    #[arg(long)]
    dollars_left: Option<f64>,
}

#[derive(Args)]
struct RequestChecksArguments {
    /// The folder that `request-captions` wrote
    requested: PathBuf,
    /// The answers of the first call, as the host wrote them
    #[arg(long, num_args = 1.., required = true)]
    answers: Vec<PathBuf>,
    /// As in `request-captions`; the earlier anticaptions are read here
    #[arg(long)]
    root: PathBuf,
    /// The captioner that checks; by default the one that wrote the captions
    #[arg(long, value_enum)]
    checker: Option<Captioner>,
    #[arg(long, value_enum)]
    thinking: Option<ThinkingLevel>,
    /// Where the checker will find the media, where that is not where the captioner found it: a
    /// checker on our own cards reads `file://<requested>/upload`
    #[arg(long)]
    media_prefix: Option<String>,
    /// Gets `upload`, with `checks.jsonl`, and `statements.parquet` and `unanswered.parquet`
    #[arg(long)]
    output: PathBuf,
    /// As in `request-captions`
    #[arg(long)]
    dollars_left: Option<f64>,
}

#[derive(Args)]
struct WriteBackArguments {
    /// The folder that `request-checks` wrote
    checked: PathBuf,
    /// The answers of the second call, as the host wrote them
    #[arg(long, num_args = 1.., required = true)]
    answers: Vec<PathBuf>,
    /// Lists that earlier runs of `write-back` wrote; their rows join this run's list, which wins
    /// where both name a row
    #[arg(long, num_args = 1..)]
    earlier: Vec<PathBuf>,
    /// Gets `new-columns.parquet`, `withheld.parquet` and `verdicts.tsv`
    #[arg(long)]
    output: PathBuf,
}

#[derive(Args)]
struct WriteCaptionsArguments {
    /// The folder that `request-captions` wrote
    requested: PathBuf,
    /// The answers of the first call, as the host wrote them
    #[arg(long, num_args = 1.., required = true)]
    answers: Vec<PathBuf>,
    /// Gets `new-columns.parquet` and `unanswered.parquet`
    #[arg(long)]
    output: PathBuf,
}

/// Refuses a captioner that may not be given these shards, or that would not find the media.
fn ensure_may_be_sent<'a>(
    captioner: Captioner,
    media_prefix: &str,
    shards: impl Iterator<Item = &'a str>,
) -> Result<()> {
    let scheme = captioner.media_scheme();
    ensure!(media_prefix.starts_with(scheme), "{} reads media under {scheme}", captioner.model());
    ensure!(!media_prefix.contains(['"', '\\']), "the media prefix holds a quote or a backslash");
    for shard in shards {
        let mut components = Path::new(shard).components();
        let Some(Component::Normal(set)) = components.next() else { bail!("{shard} does not start with a set") };
        ensure!(components.all(|part| matches!(part, Component::Normal(_))), "{shard} leaves its set");
        let is_sent = SENT_OUTSIDE.iter().any(|sent| set == OsStr::new(sent));
        ensure!(captioner.runs_on_own_cards() || is_sent, "{shard} is not sent to an outside service");
    }
    Ok(())
}

/// Refuses a batch of an outside service that could cost more than is left. A prompt's tokens are
/// bounded by a third of its bytes.
fn ensure_affordable(
    captioner: Captioner,
    thinking: ThinkingLevel,
    media_tokens: u64,
    prompt_bytes: u64,
    requests: u64,
    dollars_left: Option<f64>,
) -> Result<()> {
    if captioner.runs_on_own_cards() {
        return Ok(());
    }
    let dollars_left = dollars_left.context("an outside service needs --dollars-left")?;
    let worst = captioner.worst_price(media_tokens + prompt_bytes.div_ceil(3), requests, thinking);
    println!("{requests} requests cost ${worst:.2} at most, of ${dollars_left:.2} left");
    ensure!(worst <= dollars_left, "the batch could cost ${worst:.2}, and ${dollars_left:.2} is left");
    Ok(())
}

/// The type of media that the bytes start as.
fn media_type_of(bytes: &[u8]) -> Result<&'static str> {
    let found = MEDIA_TYPES
        .iter()
        .find(|(skipped, start, _)| bytes.get(*skipped..).is_some_and(|rest| rest.starts_with(start)));
    Ok(found.context("the media is of no known type")?.2)
}

/// The value of a row in a column of binaries of any width.
fn binary_value(column: &ArrayRef, row: usize) -> Result<&[u8]> {
    match column.data_type() {
        DataType::Binary => Ok(column.as_binary::<i32>().value(row)),
        DataType::LargeBinary => Ok(column.as_binary::<i64>().value(row)),
        DataType::BinaryView => Ok(column.as_binary_view().value(row)),
        kind => bail!("media in a column of {kind}"),
    }
}

/// The partner rows that a list gives a row: their rows, and the shard of each where the list
/// names it, which is the row's own shard where it is empty.
#[derive(Default)]
struct ListedPartners {
    rows: Vec<i32>,
    shards: Vec<String>,
}

/// The listed rows of each shard, in order and once each, with the partner rows that the list
/// gives them. A list that names a shard of a test is refused.
fn read_listed_rows(path: &Path) -> Result<Vec<(String, BTreeMap<usize, ListedPartners>)>> {
    let mut listed = BTreeMap::<String, BTreeMap<usize, ListedPartners>>::new();
    for batch in ParquetRecordBatchReaderBuilder::try_new(File::open(path)?)?.build()? {
        let batch = batch?;
        let column = |name: &str, kind: DataType| -> Result<ArrayRef> {
            let column = batch.column_by_name(name).with_context(|| format!("{} has no {name}", path.display()))?;
            Ok(cast(column, &kind)?)
        };
        let (shards, rows) = (column("shard", DataType::Utf8)?, column("row", DataType::Int64)?);
        let partners = batch.column_by_name("partner_rows").map(|column| column.as_list::<i32>());
        let partner_shards = batch.column_by_name("partner_shards").map(|column| column.as_list::<i32>());
        for at in 0..batch.num_rows() {
            let row = usize::try_from(rows.as_primitive::<Int64Type>().value(at))?;
            let shard = shards.as_string::<i32>().value(at);
            if !listed.contains_key(shard) {
                listed.insert(shard.to_string(), BTreeMap::new());
            }
            let given = listed.get_mut(shard).unwrap().entry(row).or_default();
            if let Some(partners) = partners {
                given.rows.clear();
                given.rows.extend_from_slice(partners.value(at).as_primitive::<Int32Type>().values());
                given.shards.clear();
                let shards = partner_shards.map(|shards| shards.value(at));
                let shards = shards.as_ref().map(|shards| shards.as_string::<i32>());
                given.shards.extend((0..given.rows.len()).map(|partner| {
                    shards
                        .filter(|shards| partner < shards.len())
                        .map_or(String::new(), |shards| shards.value(partner).to_string())
                }));
            }
        }
    }
    let partner_shards = listed.values().flat_map(BTreeMap::values).flat_map(|given| &given.shards);
    if let Some(shard) = listed.keys().chain(partner_shards).find(|shard| shard.contains("/test/")) {
        bail!("{shard} is a test");
    }
    Ok(listed.into_iter().collect())
}

/// A reader of the given rows of a shard, in order, with the columns of the names it has.
fn read_rows(
    path: &Path,
    rows: impl Iterator<Item = usize>,
    columns: &[&str],
) -> Result<impl Iterator<Item = Result<RecordBatch, arrow::error::ArrowError>>> {
    let builder = ParquetRecordBatchReaderBuilder::try_new(File::open(path)?)?;
    let total = usize::try_from(builder.metadata().file_metadata().num_rows())?;
    let schema = builder.schema().clone();
    let roots = (0..schema.fields().len()).filter(|&at| columns.contains(&schema.field(at).name().as_str()));
    let mask = ProjectionMask::roots(builder.parquet_schema(), roots);
    let selection = RowSelection::from_consecutive_ranges(rows.map(|row| row..row + 1), total);
    Ok(builder.with_projection(mask).with_row_selection(selection).build()?)
}

/// What one thread of `request-captions` owns: its buffers, and the records and lines it wrote.
struct MediaWorker {
    /// The bytes of the picture being copied out of a `.tar`, reused from row to row.
    media_bytes: Vec<u8>,
    /// The name of the media file being written, reused from row to row.
    media_name: String,
    lines: Vec<u8>,
    media_tokens: u64,
    requests: Int64Builder,
    shards: StringBuilder,
    rows: Int64Builder,
    fingerprints: StringBuilder,
    partner_rows: ListBuilder<Int32Builder>,
    partner_shards: ListBuilder<StringBuilder>,
    media_kinds: StringBuilder,
    media_uris: StringBuilder,
    mime_types: StringBuilder,
}

impl MediaWorker {
    fn new() -> Self {
        Self {
            media_bytes: Vec::new(),
            media_name: String::new(),
            lines: Vec::new(),
            media_tokens: 0,
            requests: Int64Builder::new(),
            shards: StringBuilder::new(),
            rows: Int64Builder::new(),
            fingerprints: StringBuilder::new(),
            partner_rows: ListBuilder::new(Int32Builder::new()),
            partner_shards: ListBuilder::new(StringBuilder::new()),
            media_kinds: StringBuilder::new(),
            media_uris: StringBuilder::new(),
            mime_types: StringBuilder::new(),
        }
    }

    /// The records of its rows, which `requests.parquet` holds besides the captioner and its
    /// thinking.
    fn finish(&mut self) -> Result<RecordBatch> {
        Ok(RecordBatch::try_from_iter([
            ("request", Arc::new(self.requests.finish()) as ArrayRef),
            ("shard", Arc::new(self.shards.finish()) as ArrayRef),
            ("row", Arc::new(self.rows.finish()) as ArrayRef),
            ("row_sha256", Arc::new(self.fingerprints.finish()) as ArrayRef),
            ("partner_rows", Arc::new(self.partner_rows.finish()) as ArrayRef),
            ("partner_shards", Arc::new(self.partner_shards.finish()) as ArrayRef),
            ("media_kind", Arc::new(self.media_kinds.finish()) as ArrayRef),
            ("media_uri", Arc::new(self.media_uris.finish()) as ArrayRef),
            ("mime_type", Arc::new(self.mime_types.finish()) as ArrayRef),
        ])?)
    }
}

/// What every request of a run shares.
struct RequestedBy<'a> {
    captioner: Captioner,
    thinking: ThinkingLevel,
    media_prefix: &'a str,
    /// The caption request of each kind of media, as `CaptionedMedia::ALL` orders them.
    prompts: [String; 3],
}

/// Writes a line that asks a captioner about one media file.
fn write_request_line(
    lines: &mut Vec<u8>,
    captioner: Captioner,
    thinking: ThinkingLevel,
    request: i64,
    media_uri: &str,
    mime_type: &str,
    prompt: &str,
) -> Result<()> {
    let limit = thinking.output_tokens_limit();
    match captioner.batch_request_format() {
        BatchRequestFormat::GoogleCloud => {
            write!(
                lines,
                r#"{{"request":{{"contents":[{{"role":"user","parts":[{{"fileData":{{"fileUri":"{media_uri}","mimeType":"{mime_type}"}}}},{{"text":"#
            )?;
            serde_json::to_writer(&mut *lines, prompt)?;
            let level = thinking.google_cloud_name();
            writeln!(
                lines,
                r#"}}]}}],"generationConfig":{{"thinkingConfig":{{"thinkingLevel":"{level}"}},"mediaResolution":"MEDIA_RESOLUTION_HIGH","maxOutputTokens":{limit}}}}}}}"#
            )?;
        }
        BatchRequestFormat::ChatCompletions => {
            let (model, thinking) = (captioner.model(), thinking.chat_completions_field());
            let kind = match CaptionedMedia::of(mime_type) {
                CaptionedMedia::Picture => "image_url",
                CaptionedMedia::Film => "video_url",
                CaptionedMedia::Recording => "audio_url",
            };
            write!(
                lines,
                r#"{{"custom_id":"{request:08}","method":"POST","url":"/v1/chat/completions","body":{{"model":"{model}",{thinking}"max_tokens":{limit},"messages":[{{"role":"user","content":[{{"type":"{kind}","{kind}":{{"url":"{media_uri}"}}}},{{"type":"text","text":"#
            )?;
            serde_json::to_writer(&mut *lines, prompt)?;
            writeln!(lines, "}}]}}]}}}}")?;
        }
    }
    Ok(())
}

/// Writes the media of a shard's listed rows into `upload`, each under its request's number, with
/// the line that asks about it and its record.
fn write_media_of_rows(
    root: &Path,
    shard: &str,
    rows: &BTreeMap<usize, ListedPartners>,
    first_request: usize,
    requested_by: &RequestedBy,
    upload: &Path,
    worker: &mut MediaWorker,
) -> Result<()> {
    let path = root.join(shard);
    let listed: Vec<usize> = rows.keys().copied().collect();
    let mut fingerprints = fingerprint_rows(&path, &listed)?;
    let schema = ParquetRecordBatchReaderBuilder::try_new(File::open(&path)?)?.schema().clone();
    let has = |name: &str| schema.column_with_name(name).is_some();
    let is_packed = has("tar_byte_offset");
    let held = PICTURES.iter().chain(&FILMS).chain(&["audio"]).find(|name| has(name)).copied();
    let media_column = if is_packed { "tar_byte_offset" } else { held.context("a shard of text has no media")? };
    let tar = if is_packed { Some(File::open(path.with_extension("tar"))?) } else { None };
    let columns = [media_column, "tar_byte_length", "partner_rows"];
    let mut listed_rows = rows.iter();
    let mut request = i64::try_from(first_request)?;
    for batch in read_rows(&path, listed.iter().copied(), &columns)? {
        let batch = batch?;
        let media = batch.column_by_name(media_column).context("the media column is gone")?;
        let lengths = batch.column_by_name("tar_byte_length");
        let held_partners = batch.column_by_name("partner_rows").map(|column| column.as_list::<i32>());
        for at in 0..batch.num_rows() {
            let (&row, given_partners) = listed_rows.next().context("more rows than were listed")?;
            let bytes: &[u8] = match (&tar, lengths) {
                (Some(tar), Some(lengths)) => {
                    let offset = cast(media, &DataType::Int64)?.as_primitive::<Int64Type>().value(at);
                    let length = cast(lengths, &DataType::Int64)?.as_primitive::<Int64Type>().value(at);
                    worker.media_bytes.resize(usize::try_from(length)?, 0);
                    tar.read_exact_at(&mut worker.media_bytes, u64::try_from(offset)?)?;
                    &worker.media_bytes
                }
                _ if media_column == "audio" => {
                    binary_value(media.as_struct().column_by_name("bytes").context("no bytes of audio")?, at)?
                }
                _ => binary_value(media, at)?,
            };
            let mime_type = media_type_of(bytes).with_context(|| format!("row {row}"))?;
            let kind = CaptionedMedia::of(mime_type);
            let captioner = requested_by.captioner;
            ensure!(captioner.describes(kind), "{} takes no {}", captioner.model(), kind.prompt_word());
            let extension = mime_type.split_once('/').map_or(mime_type, |(_, extension)| extension);
            worker.media_name.clear();
            write!(worker.media_name, "{request:08}.{extension}")?;
            fs::write(upload.join(&worker.media_name), bytes)?;

            let live = fingerprints.remove(&row).with_context(|| format!("row {row} has no fingerprint"))?;
            worker.requests.append_value(request);
            worker.shards.append_value(shard);
            worker.rows.append_value(i64::try_from(row)?);
            worker.fingerprints.append_value(&live.fingerprint);
            match (given_partners.rows.is_empty(), held_partners) {
                (true, Some(held)) if held.is_valid(at) => {
                    let held = held.value(at);
                    worker.partner_rows.values().append_slice(held.as_primitive::<Int32Type>().values());
                    (0..held.len()).for_each(|_| worker.partner_shards.values().append_value(""));
                }
                _ => {
                    worker.partner_rows.values().append_slice(&given_partners.rows);
                    given_partners.shards.iter().for_each(|shard| worker.partner_shards.values().append_value(shard));
                }
            }
            worker.partner_rows.append(true);
            worker.partner_shards.append(true);
            worker.media_kinds.append_value(kind.prompt_word());
            let media_uri = format!("{}/{}", requested_by.media_prefix, worker.media_name);
            worker.media_uris.append_value(&media_uri);
            worker.mime_types.append_value(mime_type);

            let prompt = &requested_by.prompts[CaptionedMedia::ALL.iter().position(|one| *one == kind).unwrap()];
            write_request_line(
                &mut worker.lines,
                captioner,
                requested_by.thinking,
                request,
                &media_uri,
                mime_type,
                prompt,
            )?;
            worker.media_tokens += kind.input_tokens_bound() + u64::try_from(prompt.len())?.div_ceil(3);
            request += 1;
        }
    }
    ensure!(listed_rows.next().is_none(), "a listed row is past the shard's end");
    Ok(())
}

/// A text column of one value in every row.
fn repeated(value: &str, rows: usize) -> ArrayRef {
    Arc::new(StringArray::from_iter_values(std::iter::repeat_n(value, rows)))
}

/// Writes one batch as a Parquet file that did not exist.
fn write_parquet(path: &Path, batch: &RecordBatch) -> Result<()> {
    let rows = batch.num_rows().max(1);
    let mut writer = parquet_and_tar_shards::writer(File::create_new(path)?, batch.schema(), rows)?;
    writer.write(batch)?;
    writer.close()?;
    Ok(())
}

/// All rows of a Parquet file as one batch.
fn read_parquet(path: &Path) -> Result<RecordBatch> {
    let reader = ParquetRecordBatchReaderBuilder::try_new(File::open(path)?)?;
    let schema = reader.schema().clone();
    let batches = reader.build()?.collect::<Result<Vec<_>, _>>()?;
    Ok(concat_batches(&schema, &batches)?)
}

fn request_captions(arguments: &RequestCaptionsArguments, threads: Option<NonZeroUsize>) -> Result<()> {
    let listed = read_listed_rows(&arguments.rows)?;
    let captioner = arguments.captioner;
    let thinking = captioner.thinking(arguments.thinking)?;
    ensure_may_be_sent(captioner, &arguments.media_prefix, listed.iter().map(|(shard, _)| shard.as_str()))?;
    // The rows are numbered as listed, so each worker writes the media of one shard at a time under
    // its own numbers; it reuses one buffer for the bytes it reads from a `.tar`.
    let first_requests: Vec<usize> =
        listed.iter().scan(0, |next, (_, rows)| Some(std::mem::replace(next, *next + rows.len()))).collect();
    let upload = arguments.output.join("upload");
    fs::create_dir_all(&upload)?;
    let requested_by = RequestedBy {
        captioner,
        thinking,
        media_prefix: arguments.media_prefix.trim_end_matches('/'),
        prompts: CaptionedMedia::ALL.map(|media| media.fill(CAPTION_REQUEST)),
    };
    let mut pool = worker_pools_and_footprint::spawn(threads)?;
    let mut workers: Vec<MediaWorker> = (0..pool.threads_count()).map(|_| MediaWorker::new()).collect();
    worker_pools_and_footprint::try_fold(&mut pool, listed.len(), &mut workers, |worker, shard_number| {
        let (shard, rows) = &listed[shard_number];
        write_media_of_rows(&arguments.root, shard, rows, first_requests[shard_number], &requested_by, &upload, worker)
            .with_context(|| shard.clone())
    })?;

    let requests: usize = listed.iter().map(|(_, rows)| rows.len()).sum();
    let media_tokens = workers.iter().map(|worker| worker.media_tokens).sum();
    // The lines are written last, so a batch that could cost too much leaves no batch file.
    ensure_affordable(captioner, thinking, media_tokens, 0, u64::try_from(requests)?, arguments.dollars_left)?;
    let mut lines = BufWriter::new(File::create_new(upload.join("captions.jsonl"))?);
    let mut records = Vec::with_capacity(workers.len());
    for worker in &mut workers {
        lines.write_all(&worker.lines)?;
        records.push(worker.finish()?);
    }
    lines.flush()?;
    let records = concat_batches(&records[0].schema(), &records)?;
    let mut columns: Vec<(&str, ArrayRef)> = records
        .schema_ref()
        .fields()
        .iter()
        .map(|field| field.name().as_str())
        .zip(records.columns().iter().cloned())
        .collect();
    columns.push(("captioner", repeated(captioner.name(), requests)));
    columns.push(("thinking", repeated(thinking.google_cloud_name(), requests)));
    write_parquet(&arguments.output.join("requests.parquet"), &RecordBatch::try_from_iter(columns)?)?;
    println!("{requests} requests of {} shards for {}", listed.len(), captioner.model());
    Ok(())
}

/// An answer line of Google Cloud's batch inference, borrowed from the line it was read from.
#[derive(Deserialize)]
struct GoogleCloudAnswer<'a> {
    #[serde(borrow)]
    request: GoogleCloudRequest<'a>,
    #[serde(borrow, default)]
    response: Option<GoogleCloudResponse<'a>>,
}

#[derive(Deserialize)]
struct GoogleCloudRequest<'a> {
    #[serde(borrow)]
    contents: Vec<GoogleCloudContent<'a>>,
}

#[derive(Deserialize)]
struct GoogleCloudContent<'a> {
    #[serde(borrow, default)]
    parts: Vec<GoogleCloudPart<'a>>,
}

/// One part of a Google Cloud request or answer: a media file, a thought or a piece of text.
#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct GoogleCloudPart<'a> {
    #[serde(default)]
    thought: bool,
    #[serde(borrow, default)]
    text: Option<Cow<'a, str>>,
    #[serde(borrow, default)]
    file_data: Option<GoogleCloudFile<'a>>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct GoogleCloudFile<'a> {
    #[serde(borrow)]
    file_uri: Cow<'a, str>,
}

#[derive(Deserialize)]
struct GoogleCloudResponse<'a> {
    #[serde(borrow, default)]
    candidates: Vec<GoogleCloudCandidate<'a>>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct GoogleCloudCandidate<'a> {
    #[serde(borrow, default)]
    finish_reason: Option<Cow<'a, str>>,
    #[serde(borrow, default)]
    content: Option<GoogleCloudContent<'a>>,
}

/// An answer line of a batch of chat completions, borrowed from the line it was read from.
#[derive(Deserialize)]
struct ChatCompletionsAnswer<'a> {
    #[serde(borrow)]
    custom_id: Cow<'a, str>,
    #[serde(borrow, default)]
    response: Option<ChatCompletionsResponse<'a>>,
}

#[derive(Deserialize)]
struct ChatCompletionsResponse<'a> {
    #[serde(borrow, default)]
    body: Option<ChatCompletionsBody<'a>>,
}

#[derive(Deserialize)]
struct ChatCompletionsBody<'a> {
    #[serde(borrow, default)]
    choices: Vec<ChatCompletionsChoice<'a>>,
}

#[derive(Deserialize)]
struct ChatCompletionsChoice<'a> {
    #[serde(borrow, default)]
    finish_reason: Option<Cow<'a, str>>,
    #[serde(borrow, default)]
    message: Option<ChatCompletionsMessage<'a>>,
}

#[derive(Deserialize)]
struct ChatCompletionsMessage<'a> {
    #[serde(borrow, default)]
    content: Option<Cow<'a, str>>,
}

/// The request's number and the text of an answer line, in the form of the model that answered;
/// no text where the call failed, was blocked, or stopped before its answer was whole.
fn answer_of_line(line: &str, format: BatchRequestFormat) -> Result<(usize, Option<Cow<'_, str>>)> {
    match format {
        BatchRequestFormat::GoogleCloud => {
            let answer: GoogleCloudAnswer = serde_json::from_str(line)?;
            let mut sent = answer.request.contents.into_iter().flat_map(|content| content.parts);
            let media_uri = sent.find_map(|part| part.file_data).context("a request without media")?.file_uri;
            let request = Path::new(media_uri.as_ref()).file_stem().and_then(|stem| stem.to_str()?.parse().ok());
            let candidate = answer.response.and_then(|response| response.candidates.into_iter().next());
            let is_whole = |candidate: &GoogleCloudCandidate| candidate.finish_reason.as_deref() == Some("STOP");
            let text = candidate.filter(is_whole).and_then(|candidate| {
                // An answer is one part in every pilot answer, and then it is borrowed; pieces are
                // joined.
                let parts = candidate.content?.parts.into_iter();
                let mut pieces = parts.filter(|part| !part.thought).filter_map(|part| part.text);
                let first = pieces.next()?;
                Some(pieces.fold(first, |mut whole, piece| {
                    whole.to_mut().push_str(&piece);
                    whole
                }))
            });
            Ok((request.context("a media file without a number")?, text))
        }
        BatchRequestFormat::ChatCompletions => {
            let answer: ChatCompletionsAnswer = serde_json::from_str(line)?;
            let request = answer.custom_id.parse().context("a custom_id that is no number")?;
            let choice = answer.response.and_then(|response| response.body?.choices.into_iter().next());
            let is_whole = |choice: &ChatCompletionsChoice| choice.finish_reason.as_deref() == Some("stop");
            Ok((request, choice.filter(is_whole).and_then(|choice| choice.message?.content)))
        }
    }
}

/// Calls `take` with the number and the text of every answer of the files that has a text. One
/// buffer holds the line at hand.
fn for_each_answer(
    files: &[PathBuf],
    format: BatchRequestFormat,
    mut take: impl FnMut(usize, &str) -> Result<()>,
) -> Result<()> {
    let mut line = String::new();
    for path in files {
        let mut lines = BufReader::new(File::open(path).with_context(|| path.display().to_string())?);
        loop {
            line.clear();
            if lines.read_line(&mut line)? == 0 {
                break;
            }
            if line.trim().is_empty() {
                continue;
            }
            let (request, text) = answer_of_line(&line, format).with_context(|| path.display().to_string())?;
            if let Some(text) = text {
                take(request, &text)?;
            }
        }
    }
    Ok(())
}

/// The text that follows the name of a part on the line that opens it, as in
/// `**DESCRIPTION:** A red ...`.
fn part_opening<'a>(line: &'a str, name: &str) -> Option<&'a str> {
    let after_name = line.trim_start_matches(MARKDOWN_MARKS).strip_prefix(name)?;
    after_name.trim_start_matches(['*', '`', ' ']).strip_prefix(':')
}

/// The named parts of an answer, each opened by its name at the start of a line, in the order
/// asked; none where one is missing or empty.
fn named_parts<'a, const COUNT: usize>(answer: &'a str, names: [&str; COUNT]) -> Option<[&'a str; COUNT]> {
    let mut texts = [""; COUNT];
    let (mut opened, mut text_start, mut line_start) = (0, 0, 0);
    for line in answer.split_inclusive('\n') {
        if let Some(text) = names.get(opened).and_then(|name| part_opening(line, name)) {
            if let Some(previous) = opened.checked_sub(1) {
                texts[previous] = &answer[text_start..line_start];
            }
            text_start = line_start + line.len() - text.len();
            opened += 1;
        }
        line_start += line.len();
    }
    *texts.last_mut().filter(|_| opened == COUNT)? = &answer[text_start..];
    // What closes the marks around a name, as in `**DESCRIPTION:**`, is not part of the text.
    let texts = texts.map(|text| text.trim_start_matches(['*', '`']).trim());
    texts.iter().all(|text| !text.is_empty()).then_some(texts)
}

/// Where a part of a text lies in it.
fn range_in(whole: &str, part: &str) -> Range<usize> {
    let start = part.as_ptr() as usize - whole.as_ptr() as usize;
    start..start + part.len()
}

/// Where a statement that the check judges came from: one bit an origin, since one text can be
/// a partner's caption and an earlier anticaption at once.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct StatementOrigins(u8);

impl StatementOrigins {
    /// The item's own caption, which the check has to find `TRUE`.
    const OWN_CAPTION: Self = Self(1);
    /// The own caption of a partner row, as the first call wrote it.
    const PARTNER_CAPTION: Self = Self(2);
    /// A one-detail edit of the own caption, by the first call.
    const ALTERED_CAPTION: Self = Self(4);
    /// The wrong sentence an earlier model wrote: element 1 of `qwen35_anticaption_english`.
    const EARLIER_ENGLISH_ANTICAPTION: Self = Self(8);
    /// The same of `qwen35_anticaption_chinese`.
    const EARLIER_CHINESE_ANTICAPTION: Self = Self(16);
    /// A caption the dataset came with, which the check judges and nothing else uses.
    const SOURCE_CAPTION: Self = Self(32);

    /// Every origin with its name in `verdicts.tsv`.
    const NAMED: [(Self, &str); 6] = [
        (Self::OWN_CAPTION, "own caption"),
        (Self::PARTNER_CAPTION, "partner's caption"),
        (Self::ALTERED_CAPTION, "altered caption"),
        (Self::EARLIER_ENGLISH_ANTICAPTION, "earlier English anticaption"),
        (Self::EARLIER_CHINESE_ANTICAPTION, "earlier Chinese anticaption"),
        (Self::SOURCE_CAPTION, "source caption"),
    ];

    fn include(&mut self, origin: Self) {
        self.0 |= origin.0;
    }

    fn includes(self, origin: Self) -> bool {
        self.0 & origin.0 != 0
    }

    /// Whether a `FALSE` verdict makes it a wrong caption of the row: a partner's or an altered
    /// caption that is not also the row's own.
    fn can_be_wrong_caption(self) -> bool {
        !self.includes(Self::OWN_CAPTION)
            && (self.includes(Self::PARTNER_CAPTION) || self.includes(Self::ALTERED_CAPTION))
    }
}

/// The text of a place among texts stored one after another, `ends[place]` being where it stops.
fn text_at<'a>(texts: &'a str, ends: &[usize], place: usize) -> &'a str {
    let start = place.checked_sub(1).map_or(0, |before| ends[before]);
    &texts[start..ends[place]]
}

/// The statements of one row's check. One of these serves every row of a run: each text is stored
/// once, in one buffer, and everything else refers to it by its place.
#[derive(Default)]
struct RowStatements {
    /// The texts one after another; `ends[place]` is where the text of that place stops.
    texts: String,
    ends: Vec<usize>,
    origins: Vec<StatementOrigins>,
    /// Each partner that has an answer, by its number among the row's partners, with the place of
    /// its caption.
    partner_places: Vec<(usize, usize)>,
    /// The places in the order the checker is shown them, which the row's fingerprint alone picks.
    shown_places: Vec<usize>,
}

impl RowStatements {
    fn clear(&mut self) {
        self.texts.clear();
        self.ends.clear();
        self.origins.clear();
        self.partner_places.clear();
        self.shown_places.clear();
    }

    fn text(&self, place: usize) -> &str {
        text_at(&self.texts, &self.ends, place)
    }

    /// The place of a text, which is added if the row did not have it; the origin joins those it
    /// had.
    fn place_of(&mut self, text: &str, origin: StatementOrigins) -> usize {
        let place = (0..self.ends.len()).find(|&place| self.text(place) == text).unwrap_or_else(|| {
            self.texts.push_str(text);
            self.ends.push(self.texts.len());
            self.origins.push(StatementOrigins::default());
            self.ends.len() - 1
        });
        self.origins[place].include(origin);
        place
    }

    /// Orders the statements it was given since `clear` as the checker is shown them.
    fn order(&mut self, row_sha256: &str) {
        let seed = sz::hash(row_sha256, SEED);
        let (texts, ends) = (&self.texts, &self.ends);
        self.shown_places.extend(0..ends.len());
        self.shown_places.sort_unstable_by_key(|&place| sz::hash(text_at(texts, ends, place), seed));
    }

    /// The number, from zero, under which the checker is shown the statement of a place.
    fn shown_as(&self, place: usize) -> usize {
        self.shown_places.iter().position(|&shown| shown == place).unwrap()
    }
}

/// The answers of the first call, by request: every text stored once in one buffer.
#[derive(Default)]
struct CaptionAnswers {
    texts: String,
    /// Where the description, the caption and the altered captions of a request lie; an altered
    /// caption that the answer lacks is empty.
    parts: HashMap<usize, [Range<usize>; 2 + ALTERED_CAPTIONS]>,
}

impl CaptionAnswers {
    /// Keeps an answer, or tells that it lacks a part.
    fn keep(&mut self, request: usize, answer: &str) -> bool {
        let Some([description, caption, altered]) = named_parts(answer, ["DESCRIPTION", "CAPTION", "ALTERED"]) else {
            return false;
        };
        let start = self.texts.len();
        self.texts.push_str(answer);
        let shifted = |part: &str| {
            let range = range_in(answer, part);
            start + range.start..start + range.end
        };
        let is_number = |letter: char| letter.is_ascii_digit() || matches!(letter, '.' | ')');
        let mut lines =
            altered.lines().map(|line| line.trim_start_matches(MARKDOWN_MARKS).trim_start_matches(is_number).trim());
        let mut lines = lines.by_ref().filter(|line| !line.is_empty()).map(shifted);
        let mut parts = std::array::from_fn(|_| 0..0);
        (parts[0], parts[1]) = (shifted(description), shifted(caption));
        parts[2..].iter_mut().zip(&mut lines).for_each(|(part, line)| *part = line);
        self.parts.insert(request, parts);
        true
    }

    fn part(&self, request: usize, part: usize) -> Option<&str> {
        self.parts.get(&request).map(|parts| &self.texts[parts[part].clone()]).filter(|text| !text.is_empty())
    }

    /// The altered captions of a request that its answer holds.
    fn altered(&self, request: usize) -> impl Iterator<Item = &str> {
        (2..2 + ALTERED_CAPTIONS).filter_map(move |part| self.part(request, part))
    }
}

/// The columns of `statements.parquet`, appended to one row at a time.
#[derive(Default)]
struct StatementsColumns {
    requests: Int64Builder,
    shards: StringBuilder,
    rows: Int64Builder,
    fingerprints: StringBuilder,
    media_kinds: StringBuilder,
    descriptions: StringBuilder,
    captions: StringBuilder,
    statements: ListBuilder<StringBuilder>,
    origins: ListBuilder<UInt8Builder>,
    partner_rows: ListBuilder<Int32Builder>,
    partner_shards: ListBuilder<StringBuilder>,
    partner_statements: ListBuilder<Int32Builder>,
}

fn request_checks(arguments: &RequestChecksArguments) -> Result<()> {
    let requested = read_parquet(&arguments.requested.join("requests.parquet"))?;
    let text = |name: &str| -> Result<&StringArray> {
        Ok(requested.column_by_name(name).with_context(|| format!("no column {name}"))?.as_string::<i32>())
    };
    let (shards, fingerprints, media_uris, mime_types) =
        (text("shard")?, text("row_sha256")?, text("media_uri")?, text("mime_type")?);
    let numbers = requested.column_by_name("request").context("no column request")?.as_primitive::<Int64Type>();
    let rows = requested.column_by_name("row").context("no column row")?.as_primitive::<Int64Type>();
    let partner_rows = requested.column_by_name("partner_rows").context("no column partner_rows")?.as_list::<i32>();
    let partner_shards =
        requested.column_by_name("partner_shards").context("no column partner_shards")?.as_list::<i32>();
    ensure!(requested.num_rows() > 0, "no request was recorded");
    let captioner = Captioner::named(text("captioner")?.value(0))?;
    let checker = arguments.checker.unwrap_or(captioner);
    let thinking = checker.thinking(arguments.thinking)?;
    let media_prefix = arguments.media_prefix.as_deref().map(|prefix| prefix.trim_end_matches('/'));
    ensure_may_be_sent(checker, media_prefix.unwrap_or(media_uris.value(0)), shards.iter().flatten())?;

    let mut answers = CaptionAnswers::default();
    let mut lacking = 0;
    for_each_answer(&arguments.answers, captioner.batch_request_format(), |request, answer| {
        lacking += usize::from(!answers.keep(request, answer));
        Ok(())
    })?;

    // The places of every shard's requests, and of every row among them, are built once a run.
    let mut by_shard = BTreeMap::<&str, Vec<usize>>::new();
    let mut place_of_row = HashMap::<(&str, i64), usize>::with_capacity(requested.num_rows());
    for place in 0..requested.num_rows() {
        by_shard.entry(shards.value(place)).or_default().push(place);
        place_of_row.insert((shards.value(place), rows.value(place)), place);
    }

    let upload = arguments.output.join("upload");
    fs::create_dir_all(&upload)?;
    let prompt_starts = CaptionedMedia::ALL.map(|media| media.fill(CHECK_REQUEST));
    let (mut statements, mut columns) = (RowStatements::default(), StatementsColumns::default());
    let (mut prompt, mut media_uri, mut lines) = (String::new(), String::new(), Vec::new());
    let (mut unanswered_shards, mut unanswered_rows) = (StringBuilder::new(), Int64Builder::new());
    let (mut media_tokens, mut prompt_bytes, mut checked, mut unjudged_partners) = (0, 0, 0, 0);
    for (shard, places) in &by_shard {
        let path = arguments.root.join(shard);
        let listed: Vec<usize> =
            places.iter().map(|&place| usize::try_from(rows.value(place))).collect::<Result<_, _>>()?;
        ensure!(listed.is_sorted(), "{shard} has its requests out of the order of its rows");
        let live = fingerprint_rows(&path, &listed)?;
        let names = EARLIER_ANTICAPTIONS.map(|(name, _)| name);
        let read: Vec<&str> = names.into_iter().chain(SOURCE_CAPTIONS).collect();
        let mut places = places.iter();
        for batch in read_rows(&path, listed.iter().copied(), &read)? {
            let batch = batch?;
            let earlier = names.map(|name| batch.column_by_name(name).map(|column| column.as_list::<i32>()));
            let source = SOURCE_CAPTIONS.map(|name| batch.column_by_name(name));
            for at in 0..batch.num_rows() {
                let &place = places.next().context("more rows than were requested")?;
                let request = usize::try_from(numbers.value(place))?;
                let row = usize::try_from(rows.value(place))?;
                let fingerprint = fingerprints.value(place);
                ensure!(
                    live.get(&row).is_some_and(|live| live.fingerprint == fingerprint),
                    "row {row} of {shard} changed since its media was written"
                );
                let (Some(description), Some(caption)) = (answers.part(request, 0), answers.part(request, 1)) else {
                    unanswered_shards.append_value(shard);
                    unanswered_rows.append_value(rows.value(place));
                    continue;
                };
                statements.clear();
                statements.place_of(caption, StatementOrigins::OWN_CAPTION);
                let (partners, of_shards) = (partner_rows.value(place), partner_shards.value(place));
                let (partners, of_shards) = (partners.as_primitive::<Int32Type>(), of_shards.as_string::<i32>());
                for (number, &partner_row) in partners.values().iter().enumerate() {
                    let partner_shard =
                        if of_shards.value(number).is_empty() { *shard } else { of_shards.value(number) };
                    let partner = place_of_row.get(&(partner_shard, i64::from(partner_row)));
                    let partner = partner.and_then(|&partner| usize::try_from(numbers.value(partner)).ok());
                    match partner.and_then(|partner| answers.part(partner, 1)) {
                        Some(partner_caption) => {
                            let place = statements.place_of(partner_caption, StatementOrigins::PARTNER_CAPTION);
                            statements.partner_places.push((number, place));
                        }
                        None => unjudged_partners += 1,
                    }
                }
                for altered in answers.altered(request) {
                    statements.place_of(altered, StatementOrigins::ALTERED_CAPTION);
                }
                for (column, (_, origin)) in earlier.iter().zip(EARLIER_ANTICAPTIONS) {
                    let sentences = column.filter(|column| column.is_valid(at)).map(|column| column.value(at));
                    let sentences = sentences.as_ref().map(|sentences| sentences.as_string::<i32>());
                    if let Some(sentence) =
                        sentences.filter(|sentences| sentences.len() > 1).map(|sentences| sentences.value(1))
                    {
                        statements.place_of(sentence, origin);
                    }
                }
                for column in source.into_iter().flatten() {
                    match column.data_type() {
                        DataType::Utf8 if column.is_valid(at) => {
                            statements.place_of(column.as_string::<i32>().value(at), StatementOrigins::SOURCE_CAPTION);
                        }
                        DataType::List(_) if column.is_valid(at) => {
                            let captions = column.as_list::<i32>().value(at);
                            for caption in captions.as_string::<i32>().iter().flatten().take(SOURCE_CAPTIONS_JUDGED) {
                                statements.place_of(caption, StatementOrigins::SOURCE_CAPTION);
                            }
                        }
                        _ => {}
                    }
                }
                statements.order(fingerprint);

                let mime_type = mime_types.value(place);
                let kind = CaptionedMedia::of(mime_type);
                ensure!(checker.describes(kind), "{} takes no {}", checker.model(), kind.prompt_word());
                prompt.clear();
                prompt.push_str(&prompt_starts[CaptionedMedia::ALL.iter().position(|one| *one == kind).unwrap()]);
                prompt.push_str(description);
                prompt.push_str("\n\nThe statements:\n");
                for (shown, &statement) in statements.shown_places.iter().enumerate() {
                    writeln!(prompt, "{}. {}", shown + 1, statements.text(statement))?;
                }
                media_uri.clear();
                match media_prefix {
                    Some(prefix) => {
                        let file = Path::new(media_uris.value(place)).file_name().and_then(OsStr::to_str);
                        write!(media_uri, "{prefix}/{}", file.context("a media address without a file")?)?
                    }
                    None => media_uri.push_str(media_uris.value(place)),
                }
                write_request_line(
                    &mut lines,
                    checker,
                    thinking,
                    numbers.value(place),
                    &media_uri,
                    mime_type,
                    &prompt,
                )?;
                media_tokens += kind.input_tokens_bound();
                prompt_bytes += u64::try_from(prompt.len())?;
                checked += 1;

                columns.requests.append_value(numbers.value(place));
                columns.shards.append_value(shard);
                columns.rows.append_value(rows.value(place));
                columns.fingerprints.append_value(fingerprint);
                columns.media_kinds.append_value(kind.prompt_word());
                columns.descriptions.append_value(description);
                columns.captions.append_value(caption);
                for &statement in &statements.shown_places {
                    columns.statements.values().append_value(statements.text(statement));
                    columns.origins.values().append_value(statements.origins[statement].0);
                }
                columns.statements.append(true);
                columns.origins.append(true);
                for &(number, statement) in &statements.partner_places {
                    columns.partner_rows.values().append_value(partners.value(number));
                    columns.partner_shards.values().append_value(of_shards.value(number));
                    columns.partner_statements.values().append_value(i32::try_from(statements.shown_as(statement))?);
                }
                columns.partner_rows.append(true);
                columns.partner_shards.append(true);
                columns.partner_statements.append(true);
            }
        }
        ensure!(places.next().is_none(), "a requested row of {shard} is past its end");
    }

    // The lines are written last, so a batch that could cost too much leaves no batch file.
    ensure_affordable(checker, thinking, media_tokens, prompt_bytes, checked, arguments.dollars_left)?;
    fs::write(upload.join("checks.jsonl"), &lines)?;
    let rows_checked = usize::try_from(checked)?;
    let batch = RecordBatch::try_from_iter([
        ("request", Arc::new(columns.requests.finish()) as ArrayRef),
        ("shard", Arc::new(columns.shards.finish()) as ArrayRef),
        ("row", Arc::new(columns.rows.finish()) as ArrayRef),
        ("row_sha256", Arc::new(columns.fingerprints.finish()) as ArrayRef),
        ("captioner", repeated(captioner.name(), rows_checked)),
        ("checker", repeated(checker.name(), rows_checked)),
        ("media_kind", Arc::new(columns.media_kinds.finish()) as ArrayRef),
        ("description", Arc::new(columns.descriptions.finish()) as ArrayRef),
        ("caption", Arc::new(columns.captions.finish()) as ArrayRef),
        ("statements", Arc::new(columns.statements.finish()) as ArrayRef),
        ("origins", Arc::new(columns.origins.finish()) as ArrayRef),
        ("partner_rows", Arc::new(columns.partner_rows.finish()) as ArrayRef),
        ("partner_shards", Arc::new(columns.partner_shards.finish()) as ArrayRef),
        ("partner_statements", Arc::new(columns.partner_statements.finish()) as ArrayRef),
    ])?;
    write_parquet(&arguments.output.join("statements.parquet"), &batch)?;
    let unanswered = RecordBatch::try_from_iter([
        ("shard", Arc::new(unanswered_shards.finish()) as ArrayRef),
        ("row", Arc::new(unanswered_rows.finish()) as ArrayRef),
    ])?;
    write_parquet(&arguments.output.join("unanswered.parquet"), &unanswered)?;
    println!(
        "{checked} checks for {}, {} rows unanswered, {lacking} answers lacking a part, {unjudged_partners} partners \
         without a caption",
        checker.model(),
        unanswered.num_rows()
    );
    Ok(())
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Verdict {
    True,
    False,
    Unsure,
}

impl Verdict {
    fn name(self) -> &'static str {
        match self {
            Self::True => "TRUE",
            Self::False => "FALSE",
            Self::Unsure => "UNSURE",
        }
    }
}

/// The verdict of a line as `3: FALSE - the hydrant is red`: the statement's number from one, the
/// verdict, and the detail that follows it.
fn verdict_of(line: &str) -> Option<(usize, Verdict, &str)> {
    let (number, judgment) = line.split_once(':')?;
    let judgment = judgment.trim_matches(MARKDOWN_MARKS);
    let word_end = judgment.find(|letter: char| !letter.is_ascii_uppercase()).unwrap_or(judgment.len());
    let verdict = match &judgment[..word_end] {
        "TRUE" => Verdict::True,
        "FALSE" => Verdict::False,
        "UNSURE" => Verdict::Unsure,
        _ => return None,
    };
    let detail = judgment[word_end..].trim_matches(MARKDOWN_MARKS);
    Some((number.trim_matches(MARKDOWN_MARKS).parse().ok()?, verdict, detail))
}

/// The columns `write-back` appends to, one row at a time, and the verdicts of the row at hand.
struct CheckedColumns {
    captions: ListBuilder<StringBuilder>,
    wrong_captions: ListBuilder<StringBuilder>,
    /// The verdict of each statement of the row at hand, in the order shown, and where its detail
    /// lies in the answer; reused from row to row.
    verdicts: Vec<Option<(Verdict, Range<usize>)>>,
}

impl CheckedColumns {
    fn new() -> Self {
        let lists = || ListBuilder::new(StringBuilder::new());
        Self { captions: lists(), wrong_captions: lists(), verdicts: Vec::new() }
    }

    /// Reads the verdicts of a row's answer, one for each of its statements, or tells what is
    /// wrong.
    fn read_verdicts(&mut self, statements: usize, answer: &str, verdict_lines: &str) -> Result<(), &'static str> {
        self.verdicts.clear();
        self.verdicts.resize(statements, None);
        for line in verdict_lines.lines().filter(|line| !line.trim().is_empty()) {
            let (number, verdict, detail) = verdict_of(line).ok_or("a verdict line does not parse")?;
            let slot = number.checked_sub(1).and_then(|shown| self.verdicts.get_mut(shown));
            // A `FALSE` without the detail that contradicts the statement admits nothing.
            let verdict = if verdict == Verdict::False && detail.is_empty() { Verdict::Unsure } else { verdict };
            if slot.ok_or("a verdict names no statement")?.replace((verdict, range_in(answer, detail))).is_some() {
                return Err("a statement has two verdicts");
            }
        }
        if self.verdicts.contains(&None) { Err("a statement has no verdict") } else { Ok(()) }
    }

    /// Appends a row's two new columns from the verdicts just read, or appends nothing and tells
    /// why. `origins` and the texts from `first_text` on are the row's statements in the order
    /// shown.
    fn append(
        &mut self,
        origins: &[u8],
        texts: &StringArray,
        first_text: usize,
        description: &str,
        caption: &str,
    ) -> Result<(), &'static str> {
        if description.len() > LONGEST_DESCRIPTION {
            return Err("the description is over 4,096 bytes");
        }
        let verdicts = &self.verdicts;
        let judged = |shown: usize| {
            let verdict = verdicts[shown].as_ref().map_or(Verdict::Unsure, |(verdict, _)| *verdict);
            (StatementOrigins(origins[shown]), verdict)
        };
        let own_is_confirmed = |shown: usize| {
            let (origins, verdict) = judged(shown);
            origins.includes(StatementOrigins::OWN_CAPTION) && verdict == Verdict::True
        };
        if !(0..origins.len()).any(own_is_confirmed) {
            return Err("its own caption is not confirmed");
        }
        let wrong = (0..origins.len()).filter(|&shown| {
            let (origins, verdict) = judged(shown);
            origins.can_be_wrong_caption() && verdict == Verdict::False
        });
        for shown in wrong {
            self.wrong_captions.values().append_value(texts.value(first_text + shown));
        }
        self.wrong_captions.append(true);
        self.captions.values().append_value(description);
        self.captions.values().append_value(caption);
        self.captions.append(true);
        Ok(())
    }
}

/// A tab-separated field: the text without the tabs and line ends that would break its line.
fn write_field(out: &mut impl std::io::Write, text: &str) -> std::io::Result<()> {
    for (order, piece) in text.split(['\t', '\n', '\r']).enumerate() {
        if order != 0 {
            out.write_all(b" ")?;
        }
        out.write_all(piece.as_bytes())?;
    }
    Ok(())
}

fn write_back(arguments: &WriteBackArguments) -> Result<()> {
    let checked = read_parquet(&arguments.checked.join("statements.parquet"))?;
    ensure!(checked.num_rows() > 0, "no check was recorded");
    let text = |name: &str| -> Result<&StringArray> {
        Ok(checked.column_by_name(name).with_context(|| format!("no column {name}"))?.as_string::<i32>())
    };
    let list = |name: &str| -> Result<&ListArray> {
        Ok(checked.column_by_name(name).with_context(|| format!("no column {name}"))?.as_list::<i32>())
    };
    let (shards, fingerprints, captions) = (text("shard")?, text("row_sha256")?, text("caption")?);
    let numbers = checked.column_by_name("request").context("no column request")?.as_primitive::<Int64Type>();
    let rows = checked.column_by_name("row").context("no column row")?.as_primitive::<Int64Type>();
    let (statements, origins) = (list("statements")?, list("origins")?);
    let (partner_rows, partner_statements) = (list("partner_rows")?, list("partner_statements")?);
    let partner_shard_values = list("partner_shards")?.values().as_string::<i32>();
    let statement_texts = statements.values().as_string::<i32>();
    let origin_bits: &UInt8Array = origins.values().as_primitive::<UInt8Type>();
    let partner_row_values: &Int32Array = partner_rows.values().as_primitive::<Int32Type>();
    let partner_statement_values: &Int32Array = partner_statements.values().as_primitive::<Int32Type>();
    let captioner = Captioner::named(text("captioner")?.value(0))?;
    let checker = Captioner::named(text("checker")?.value(0))?;
    let place_of_request: HashMap<i64, usize> =
        numbers.values().iter().enumerate().map(|(place, &request)| (request, place)).collect();

    fs::create_dir_all(&arguments.output)?;
    let mut verdict_lines = BufWriter::new(File::create_new(arguments.output.join("verdicts.tsv"))?);
    writeln!(verdict_lines, "shard\trow\torigin\tpartner\tverdict\tdetail\tstatement")?;
    let mut columns = CheckedColumns::new();
    let (mut new_shards, mut new_rows, mut new_fingerprints) =
        (StringBuilder::new(), Int64Builder::new(), StringBuilder::new());
    let (mut withheld_shards, mut withheld_rows, mut withheld_reasons) =
        (StringBuilder::new(), Int64Builder::new(), StringBuilder::new());
    let mut answered = vec![false; checked.num_rows()];
    let mut written = HashSet::<(&str, i64)>::with_capacity(checked.num_rows());
    for_each_answer(&arguments.answers, checker.batch_request_format(), |request, answer| {
        let &place = place_of_request.get(&i64::try_from(request)?).context("an answer to no recorded request")?;
        ensure!(!std::mem::replace(&mut answered[place], true), "request {request} has two answers");
        let (shard, row) = (shards.value(place), rows.value(place));
        let texts = statements.value_offsets()[place]..statements.value_offsets()[place + 1];
        let (first_text, count) = (usize::try_from(texts.start)?, usize::try_from(texts.end - texts.start)?);
        let first_origin = usize::try_from(origins.value_offsets()[place])?;
        let row_origins = &origin_bits.values()[first_origin..first_origin + count];
        let parts = named_parts(answer, ["DESCRIPTION", "VERDICTS"]);
        let judged = parts.ok_or("a part is missing").and_then(|[description, lines]| {
            columns.read_verdicts(count, answer, lines)?;
            Ok(description)
        });
        let appended = judged.and_then(|description| {
            // A row that is withheld below still reports the verdicts on its statements.
            for shown in 0..count {
                let (verdict, detail) = columns.verdicts[shown].clone().unwrap();
                let partners = partner_statements.value_offsets()[place]..partner_statements.value_offsets()[place + 1];
                let partners = usize::try_from(partners.start).unwrap()..usize::try_from(partners.end).unwrap();
                for (origin, name) in StatementOrigins::NAMED {
                    if !StatementOrigins(row_origins[shown]).includes(origin) {
                        continue;
                    }
                    let is_this = |partner: &usize| partner_statement_values.value(*partner) as usize == shown;
                    let of_partners = origin == StatementOrigins::PARTNER_CAPTION;
                    let mut sources = partners.clone().filter(|partner| of_partners && is_this(partner)).map(Some);
                    let first = sources.next().unwrap_or(None);
                    for source in std::iter::once(first).chain(sources) {
                        write!(verdict_lines, "{shard}\t{row}\t{name}\t").ok();
                        if let Some(partner) = source {
                            let partner_shard = partner_shard_values.value(partner);
                            let separator = if partner_shard.is_empty() { "" } else { ":" };
                            let partner_row = partner_row_values.value(partner);
                            write!(verdict_lines, "{partner_shard}{separator}{partner_row}").ok();
                        }
                        write!(verdict_lines, "\t{}\t", verdict.name()).ok();
                        write_field(&mut verdict_lines, &answer[detail.clone()]).ok();
                        write!(verdict_lines, "\t").ok();
                        write_field(&mut verdict_lines, statement_texts.value(first_text + shown)).ok();
                        writeln!(verdict_lines).ok();
                    }
                }
            }
            columns.append(row_origins, statement_texts, first_text, description, captions.value(place))
        });
        match appended {
            Ok(()) => {
                new_shards.append_value(shard);
                new_rows.append_value(row);
                new_fingerprints.append_value(fingerprints.value(place));
                written.insert((shard, row));
            }
            Err(reason) => {
                withheld_shards.append_value(shard);
                withheld_rows.append_value(row);
                withheld_reasons.append_value(reason);
            }
        }
        Ok(())
    })?;
    verdict_lines.flush()?;
    for place in (0..checked.num_rows()).filter(|&place| !answered[place]) {
        withheld_shards.append_value(shards.value(place));
        withheld_rows.append_value(rows.value(place));
        withheld_reasons.append_value("its check has no whole answer");
    }

    // The rows of earlier runs that this one did not write again join its list.
    let names = [
        format!("{}_caption_english", captioner.column_prefix()),
        format!("{}_anticaption_english", captioner.column_prefix()),
    ];
    for path in &arguments.earlier {
        let earlier = read_parquet(path)?;
        let column =
            |name: &str| earlier.column_by_name(name).with_context(|| format!("{} has no {name}", path.display()));
        let (shards, fingerprints) = (column("shard")?.as_string::<i32>(), column("row_sha256")?.as_string::<i32>());
        let rows = column("row")?.as_primitive::<Int64Type>();
        let (captions, wrong_captions) = (column(&names[0])?.as_list::<i32>(), column(&names[1])?.as_list::<i32>());
        for place in 0..earlier.num_rows() {
            if written.contains(&(shards.value(place), rows.value(place))) {
                continue;
            }
            new_shards.append_value(shards.value(place));
            new_rows.append_value(rows.value(place));
            new_fingerprints.append_value(fingerprints.value(place));
            for (builder, list) in [(&mut columns.captions, captions), (&mut columns.wrong_captions, wrong_captions)] {
                list.value(place)
                    .as_string::<i32>()
                    .iter()
                    .flatten()
                    .for_each(|text| builder.values().append_value(text));
                builder.append(true);
            }
        }
    }

    let new_columns = RecordBatch::try_from_iter([
        ("shard", Arc::new(new_shards.finish()) as ArrayRef),
        ("row", Arc::new(new_rows.finish()) as ArrayRef),
        ("row_sha256", Arc::new(new_fingerprints.finish()) as ArrayRef),
        (names[0].as_str(), Arc::new(columns.captions.finish()) as ArrayRef),
        (names[1].as_str(), Arc::new(columns.wrong_captions.finish()) as ArrayRef),
    ])?;
    write_parquet(&arguments.output.join("new-columns.parquet"), &new_columns)?;
    let withheld = RecordBatch::try_from_iter([
        ("shard", Arc::new(withheld_shards.finish()) as ArrayRef),
        ("row", Arc::new(withheld_rows.finish()) as ArrayRef),
        ("reason", Arc::new(withheld_reasons.finish()) as ArrayRef),
    ])?;
    write_parquet(&arguments.output.join("withheld.parquet"), &withheld)?;
    println!("{} rows given columns, {} withheld", new_columns.num_rows(), withheld.num_rows());
    Ok(())
}

fn write_captions(arguments: &WriteCaptionsArguments) -> Result<()> {
    let requested = read_parquet(&arguments.requested.join("requests.parquet"))?;
    ensure!(requested.num_rows() > 0, "no request was recorded");
    let text = |name: &str| -> Result<&StringArray> {
        Ok(requested.column_by_name(name).with_context(|| format!("no column {name}"))?.as_string::<i32>())
    };
    let list = |name: &str| -> Result<&ListArray> {
        Ok(requested.column_by_name(name).with_context(|| format!("no column {name}"))?.as_list::<i32>())
    };
    let (shards, fingerprints) = (text("shard")?, text("row_sha256")?);
    let numbers = requested.column_by_name("request").context("no column request")?.as_primitive::<Int64Type>();
    let rows = requested.column_by_name("row").context("no column row")?.as_primitive::<Int64Type>();
    let (partner_rows, partner_shards) = (list("partner_rows")?, list("partner_shards")?);
    let captioner = Captioner::named(text("captioner")?.value(0))?;

    let mut answers = CaptionAnswers::default();
    for_each_answer(&arguments.answers, captioner.batch_request_format(), |request, answer| {
        answers.keep(request, answer);
        Ok(())
    })?;
    let mut request_of_row = HashMap::<(&str, i64), usize>::with_capacity(requested.num_rows());
    for place in 0..requested.num_rows() {
        request_of_row.insert((shards.value(place), rows.value(place)), usize::try_from(numbers.value(place))?);
    }

    let lists = || ListBuilder::new(StringBuilder::new());
    let (mut captions, mut wrong_captions, mut statements) = (lists(), lists(), RowStatements::default());
    let (mut new_shards, mut new_rows, mut new_fingerprints) =
        (StringBuilder::new(), Int64Builder::new(), StringBuilder::new());
    let (mut unanswered_shards, mut unanswered_rows) = (StringBuilder::new(), Int64Builder::new());
    for place in 0..requested.num_rows() {
        let request = usize::try_from(numbers.value(place))?;
        let shard = shards.value(place);
        let whole = answers.part(request, 0).zip(answers.part(request, 1));
        let Some((description, caption)) = whole.filter(|(description, _)| description.len() <= LONGEST_DESCRIPTION)
        else {
            unanswered_shards.append_value(shard);
            unanswered_rows.append_value(rows.value(place));
            continue;
        };
        // One store of the row's statements drops a wrong caption that repeats the own caption or
        // another wrong one.
        statements.clear();
        statements.place_of(caption, StatementOrigins::OWN_CAPTION);
        for altered in answers.altered(request) {
            statements.place_of(altered, StatementOrigins::ALTERED_CAPTION);
        }
        let (partners, of_shards) = (partner_rows.value(place), partner_shards.value(place));
        let (partners, of_shards) = (partners.as_primitive::<Int32Type>(), of_shards.as_string::<i32>());
        for (number, &partner_row) in partners.values().iter().enumerate() {
            let partner_shard = if of_shards.value(number).is_empty() { shard } else { of_shards.value(number) };
            let partner = request_of_row.get(&(partner_shard, i64::from(partner_row)));
            if let Some(partner_caption) = partner.and_then(|&partner| answers.part(partner, 1)) {
                statements.place_of(partner_caption, StatementOrigins::PARTNER_CAPTION);
            }
        }
        captions.values().append_value(description);
        captions.values().append_value(caption);
        captions.append(true);
        for statement in
            (0..statements.ends.len()).filter(|&statement| statements.origins[statement].can_be_wrong_caption())
        {
            wrong_captions.values().append_value(statements.text(statement));
        }
        wrong_captions.append(true);
        new_shards.append_value(shard);
        new_rows.append_value(rows.value(place));
        new_fingerprints.append_value(fingerprints.value(place));
    }

    fs::create_dir_all(&arguments.output)?;
    let prefix = captioner.column_prefix();
    let names = [format!("{prefix}_caption_english"), format!("{prefix}_anticaption_english")];
    let new_columns = RecordBatch::try_from_iter([
        ("shard", Arc::new(new_shards.finish()) as ArrayRef),
        ("row", Arc::new(new_rows.finish()) as ArrayRef),
        ("row_sha256", Arc::new(new_fingerprints.finish()) as ArrayRef),
        (names[0].as_str(), Arc::new(captions.finish()) as ArrayRef),
        (names[1].as_str(), Arc::new(wrong_captions.finish()) as ArrayRef),
    ])?;
    write_parquet(&arguments.output.join("new-columns.parquet"), &new_columns)?;
    let unanswered = RecordBatch::try_from_iter([
        ("shard", Arc::new(unanswered_shards.finish()) as ArrayRef),
        ("row", Arc::new(unanswered_rows.finish()) as ArrayRef),
    ])?;
    write_parquet(&arguments.output.join("unanswered.parquet"), &unanswered)?;
    println!("{} rows given columns, {} unanswered", new_columns.num_rows(), unanswered.num_rows());
    Ok(())
}

fn main() -> Result<()> {
    let arguments = Arguments::parse();
    match &arguments.verb {
        Verb::RequestCaptions(request) => request_captions(request, arguments.threads),
        Verb::RequestChecks(request) => request_checks(request),
        Verb::WriteBack(request) => write_back(request),
        Verb::WriteCaptions(request) => write_captions(request),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_prompt_names_only_what_its_media_carries() {
        let film = CaptionedMedia::Film.fill(CAPTION_REQUEST);
        assert!(film.contains("It has no sound track") && !film.contains("audible"));
        let recording = CaptionedMedia::Recording.fill(CHECK_REQUEST);
        assert!(recording.contains("Nothing visible is known") && !recording.contains('{'));
        assert!(!CaptionedMedia::Picture.fill(CAPTION_REQUEST).contains("sound"));
    }

    #[test]
    fn only_listed_sets_leave_and_only_inside_their_folder() {
        let outside = |shard| ensure_may_be_sent(Captioner::Gemini4Hydrogen, "gs://bucket/folder", [shard].into_iter());
        assert!(outside("cc12m/v4/train/all-00000.parquet").is_ok());
        assert!(outside("ucf-crime/v4/train/captioned-00000.parquet").is_err());
        assert!(outside("cc12m/../ucf-crime/v4/train/captioned-00000.parquet").is_err());
        let own = [("file:///media", true), ("gs://bucket", false)];
        for (prefix, is_allowed) in own {
            let shards = ["ucf-crime/v4/train/captioned-00000.parquet"].into_iter();
            assert_eq!(ensure_may_be_sent(Captioner::Glimmer15, prefix, shards).is_ok(), is_allowed);
        }
        assert!(!Captioner::Glimmer15.describes(CaptionedMedia::Recording));
    }

    #[test]
    fn a_batch_over_what_is_left_is_refused() {
        let afford = |left| ensure_affordable(Captioner::Gemini4Hydrogen, ThinkingLevel::Low, 400_000, 0, 400, left);
        assert!(afford(Some(6.0)).is_ok());
        assert!(afford(Some(3.0)).is_err());
        assert!(afford(None).is_err());
        assert!(ensure_affordable(Captioner::Qwen4, ThinkingLevel::None, 400_000, 0, 400, None).is_ok());
    }

    #[test]
    fn parts_open_at_line_starts_under_any_marks() {
        let answer = "**DESCRIPTION:** A red hydrant. VERDICTS: are below.\r\n\r\n`VERDICTS`:\n1: TRUE\n";
        let [description, verdicts] = named_parts(answer, ["DESCRIPTION", "VERDICTS"]).unwrap();
        assert_eq!(description, "A red hydrant. VERDICTS: are below.");
        assert_eq!(verdicts, "1: TRUE");
        assert!(named_parts("DESCRIPTION: A red hydrant.", ["DESCRIPTION", "VERDICTS"]).is_none());
    }

    #[test]
    fn an_answer_keeps_the_altered_captions_it_has() {
        let mut answers = CaptionAnswers::default();
        let answer = "DESCRIPTION: A red hydrant.\nCAPTION: A red hydrant by a road.\nALTERED:\n1. A blue hydrant by a road.\n- A red hydrant by a river.";
        assert!(answers.keep(7, answer) && !answers.keep(8, "DESCRIPTION: only this"));
        assert_eq!(answers.part(7, 1), Some("A red hydrant by a road."));
        assert_eq!(answers.altered(7).collect::<Vec<_>>(), ["A blue hydrant by a road.", "A red hydrant by a river."]);
        assert_eq!(answers.altered(8).count(), 0);
    }

    #[test]
    fn a_text_from_two_places_is_one_statement() {
        let mut statements = RowStatements::default();
        let own = statements.place_of("a red hydrant", StatementOrigins::OWN_CAPTION);
        let partner = statements.place_of("a red hydrant", StatementOrigins::PARTNER_CAPTION);
        let other = statements.place_of("a blue hydrant", StatementOrigins::PARTNER_CAPTION);
        statements.place_of("a blue hydrant", StatementOrigins::EARLIER_CHINESE_ANTICAPTION);
        statements.order("fingerprint");
        assert_eq!((own, partner, statements.ends.len()), (0, 0, 2));
        assert!(!statements.origins[own].can_be_wrong_caption() && statements.origins[other].can_be_wrong_caption());
        assert_eq!(statements.shown_places[statements.shown_as(other)], other);
    }

    #[test]
    fn only_a_contradicted_candidate_becomes_a_wrong_caption() {
        let own = StatementOrigins::OWN_CAPTION.0;
        let partner = StatementOrigins::PARTNER_CAPTION.0;
        let origins = [own, partner, partner, StatementOrigins::ALTERED_CAPTION.0];
        let texts = StringArray::from(vec!["own", "alike", "other", "altered"]);
        let mut columns = CheckedColumns::new();
        let answer = "1: TRUE\n- **2**: TRUE\n3: FALSE — the hydrant is red\n4: FALSE";
        columns.read_verdicts(4, answer, answer).unwrap();
        assert_eq!(columns.verdicts[3].as_ref().map(|(verdict, _)| *verdict), Some(Verdict::Unsure));
        columns.append(&origins, &texts, 0, "description", "own").unwrap();
        let wrong = columns.wrong_captions.finish();
        assert_eq!(wrong.value(0).as_string::<i32>().iter().flatten().collect::<Vec<_>>(), ["other"]);

        assert_eq!(columns.read_verdicts(4, answer, "1: TRUE\n1: FALSE - no"), Err("a statement has two verdicts"));
        columns.read_verdicts(1, "1: UNSURE", "1: UNSURE").unwrap();
        assert_eq!(columns.append(&[own], &texts, 0, "description", "own"), Err("its own caption is not confirmed"));
    }

    #[test]
    fn an_answer_that_stopped_inside_its_thinking_gives_no_text() {
        let request = r#""request":{"contents":[{"role":"user","parts":[{"fileData":{"fileUri":"gs://b/f/00000017.jpeg","mimeType":"image/jpeg"}},{"text":"p"}]}]}"#;
        let whole = format!(
            r#"{{{request},"response":{{"candidates":[{{"finishReason":"STOP","content":{{"parts":[{{"thought":true,"text":"hm"}},{{"text":"DESCRIPTION: a"}}]}}}}]}}}}"#
        );
        let (number, text) = answer_of_line(&whole, BatchRequestFormat::GoogleCloud).unwrap();
        assert_eq!((number, text.as_deref()), (17, Some("DESCRIPTION: a")));
        let cut = format!(
            r#"{{{request},"response":{{"candidates":[{{"finishReason":"MAX_TOKENS","content":{{"parts":[{{"thought":true,"text":"hm"}}]}}}}]}}}}"#
        );
        assert_eq!(answer_of_line(&cut, BatchRequestFormat::GoogleCloud).unwrap(), (17, None));
        let blocked = format!(r#"{{{request},"response":{{}},"status":"blocked"}}"#);
        assert_eq!(answer_of_line(&blocked, BatchRequestFormat::GoogleCloud).unwrap(), (17, None));
        let local = r#"{"custom_id":"00000017","response":{"body":{"choices":[{"finish_reason":"stop","message":{"content":"CAPTION: b"}}]}}}"#;
        let (number, text) = answer_of_line(local, BatchRequestFormat::ChatCompletions).unwrap();
        assert_eq!((number, text.as_deref()), (17, Some("CAPTION: b")));
    }

    #[test]
    fn a_request_line_is_one_object_in_its_host_form() {
        let mut lines = Vec::new();
        let prompt = "a \"quoted\"\nprompt";
        for captioner in [Captioner::Gemini4Hydrogen, Captioner::Qwen4] {
            write_request_line(
                &mut lines,
                captioner,
                captioner.thinking(None).unwrap(),
                17,
                "x://m/00000017.mp4",
                "video/mp4",
                prompt,
            )
            .unwrap();
        }
        let lines: Vec<serde_json::Value> = lines
            .split(|byte| *byte == b'\n')
            .filter(|line| !line.is_empty())
            .map(|line| serde_json::from_slice(line).unwrap())
            .collect();
        assert_eq!(lines[0].pointer("/request/contents/0/parts/1/text").unwrap(), prompt);
        assert_eq!(lines[0].pointer("/request/generationConfig/maxOutputTokens").unwrap(), 2500);
        assert_eq!(lines[1].pointer("/body/messages/0/content/0/video_url/url").unwrap(), "x://m/00000017.mp4");
        assert_eq!(lines[1].pointer("/body/chat_template_kwargs/enable_thinking").unwrap(), false);
        assert_eq!(lines[1]["custom_id"], "00000017");
    }
}
