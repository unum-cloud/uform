//! Wikipedia: retrieval pairs from the articles of USearchWiki, in many languages.
//!
//! The articles are read from the main files of USearchWiki, a folder or a prefix of its bucket, so
//! there is no download to fetch. `export` writes three sets:
//!
//! - `wikipedia-sections` pairs the title of a section with its text, beside sections of the same
//!   article that are neither its neighbours nor its relatives;
//! - `wikipedia-anchors` pairs the words of links with the lead of the article they reach;
//! - `wikipedia-aligned` pairs a subject's title with its lead, in many languages.
//!
//! `hold-out` lists the articles that never train, the last of the shuffle beside those that hold
//! the passages of tests, and `export` leaves them out. Both have arguments that no other dataset
//! needs, so they are verbs of their own rather than sets.
//!
//! File: scripts/datasets/wikipedia.rs
//! Author: Ash Vardanian
//! Date: December 27, 2026

use std::collections::{BTreeMap, HashMap, HashSet};
use std::fmt::Write as _;
use std::fs::{self, File};
use std::io::{BufWriter, Write as _};
use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Arc;
use std::time::{Duration, Instant};

use anyhow::{Result, bail};
use arrow::array::{
    Array, ArrayRef, AsArray, FixedSizeBinaryArray, ListBuilder, RecordBatch, StringArray, StringBuilder, StructArray,
    UInt32Array,
};
use arrow::compute::concat_batches;
use arrow::datatypes::{DataType, Field, Schema, UInt8Type, UInt16Type, UInt32Type};
use bytes::{Buf, Bytes};
use clap::Args;
use forkunion as fu;
use memmap2::Mmap;
use parquet::arrow::ProjectionMask;
use parquet::arrow::arrow_reader::{ArrowReaderMetadata, ParquetRecordBatchReaderBuilder};
use parquet::errors::{ParquetError, Result as ParquetResult};
use parquet::file::metadata::ParquetMetaDataReader;
use parquet::file::reader::{ChunkReader, Length};
use stringzilla as sz;

use crate::library::downloads_and_row_readers::Dataset;
use crate::library::parquet_and_tar_shards;
use crate::library::worker_pools_and_footprint::{map_in_order, try_fold, try_for_each_mut};

pub const DATASET: Dataset = Dataset { name: "wikipedia", sources: &[], sets: &[] };

enum Address {
    Local(File),
    Remote(String),
}

struct Stem {
    address: Address,
    size: u64,
    metadata: ArrowReaderMetadata,
}

struct Wiki {
    stems: Vec<Stem>,
    agent: ureq::Agent,
}

/// The ranges of a file that hold the columns of one row group.
struct Ranges {
    size: u64,
    pieces: Vec<(u64, Bytes)>,
}

impl Length for Ranges {
    fn len(&self) -> u64 {
        self.size
    }
}

impl ChunkReader for Ranges {
    type T = bytes::buf::Reader<Bytes>;

    fn get_read(&self, start: u64) -> ParquetResult<Self::T> {
        let holds = |(first, piece): &&(u64, Bytes)| (*first..*first + piece.len() as u64).contains(&start);
        let (first, piece) = self
            .pieces
            .iter()
            .find(holds)
            .ok_or_else(|| ParquetError::General(format!("byte {start} was not read")))?;
        Ok(piece.slice((start - first) as usize..).reader())
    }

    fn get_bytes(&self, start: u64, length: usize) -> ParquetResult<Bytes> {
        let rest = self.get_read(start)?.into_inner();
        if rest.len() < length {
            Err(ParquetError::EOF(format!("{length} bytes at {start}")))
        } else {
            Ok(rest.slice(..length))
        }
    }
}

impl Address {
    fn read(&self, agent: &ureq::Agent, first: u64, length: usize) -> Result<Bytes> {
        let mut bytes = Vec::with_capacity(length);
        let url = match self {
            Address::Local(file) => {
                bytes.resize(length, 0);
                file.read_exact_at(&mut bytes, first)?;
                return Ok(bytes.into());
            }
            Address::Remote(url) => url,
        };
        let mut wait = Duration::from_millis(500);
        loop {
            let range = format!("bytes={first}-{}", first + length as u64 - 1);
            bytes.clear();
            let read = agent.get(url).header("Range", range).call().map_err(anyhow::Error::from).and_then(|reply| {
                std::io::copy(&mut reply.into_body().into_reader(), &mut bytes).map_err(anyhow::Error::from)
            });
            match read {
                Ok(_) if bytes.len() == length => return Ok(bytes.into()),
                Err(failure) if wait > Duration::from_secs(60) => return Err(failure),
                Ok(_) if wait > Duration::from_secs(60) => bail!("short replies"),
                _ => std::thread::sleep(wait),
            }
            wait *= 2;
        }
    }
}

fn aws(arguments: &[&str], profile: Option<&str>) -> Result<String> {
    let output =
        Command::new("aws").args(arguments).args(profile.map(|name| ["--profile", name]).iter().flatten()).output()?;
    if !output.status.success() {
        bail!("{}", String::from_utf8_lossy(&output.stderr));
    }
    Ok(String::from_utf8(output.stdout)?)
}

/// Whether a name is a main file's, `<first>-<end>.parquet`, and not a model's beside it.
fn is_main(name: &str) -> bool {
    let stem = name.strip_suffix(".parquet").unwrap_or_default();
    !stem.is_empty() && stem.bytes().all(|byte| byte.is_ascii_digit() || byte == b'-')
}

impl Wiki {
    /// Opens the main files under a local folder or an `s3://` prefix, in the order of the shuffle.
    fn open(folder: &str, profile: Option<&str>, pool: &mut fu::ThreadPool) -> Result<Self> {
        let mut found = Vec::new();
        if folder.starts_with("s3://") {
            let listed = aws(&["s3", "ls", folder], profile)?;
            let fields = listed.lines().map(|line| line.split_whitespace().collect::<Vec<_>>());
            let files: Vec<_> = fields.filter(|fields| fields.len() == 4 && is_main(fields[3])).collect();
            let sign = |at: usize| {
                let fields = &files[at];
                let url = aws(&["s3", "presign", &format!("{folder}{}", fields[3]), "--expires-in", "43200"], profile)?;
                Ok((fields[3].to_string(), Address::Remote(url.trim().to_string()), fields[2].parse()?))
            };
            found = map_in_order(pool, files.len(), sign)?.into_iter().collect::<Result<_>>()?;
        } else {
            for entry in std::fs::read_dir(folder)? {
                let (name, path) = (entry.as_ref().unwrap().file_name().into_string().unwrap(), entry?.path());
                if is_main(&name) {
                    let file = File::open(path)?;
                    let size = file.metadata()?.len();
                    found.push((name, Address::Local(file), size));
                }
            }
        }
        found.sort_by(|a, b| a.0.cmp(&b.0));
        let agent = ureq::Agent::config_builder().timeout_global(Some(Duration::from_secs(120))).build().new_agent();
        let footers = map_in_order(pool, found.len(), |at| -> Result<ArrowReaderMetadata> {
            let (_, address, size) = &found[at];
            let tail = address.read(&agent, size - 8, 8)?;
            let footer = u32::from_le_bytes(tail[..4].try_into()?);
            let footer = address.read(&agent, size - 8 - u64::from(footer), usize::try_from(footer)?)?;
            let metadata = ParquetMetaDataReader::decode_metadata(&footer)?;
            Ok(ArrowReaderMetadata::try_new(metadata.into(), Default::default())?)
        })?;
        let stems = found
            .into_iter()
            .zip(footers)
            .map(|((_, address, size), metadata)| Ok(Stem { address, size, metadata: metadata? }));
        Ok(Self { stems: stems.collect::<Result<_>>()?, agent })
    }

    /// Every row group as its file, its place in the file and its first row in the shuffle.
    fn groups(&self) -> Vec<(usize, usize, u64)> {
        let mut first_row = 0;
        let mut groups = Vec::new();
        for (stem, file) in self.stems.iter().enumerate() {
            for (group, metadata) in file.metadata.metadata().row_groups().iter().enumerate() {
                groups.push((stem, group, first_row));
                first_row += metadata.num_rows() as u64;
            }
        }
        groups
    }

    fn group_rows(&self, stem: usize, group: usize) -> u64 {
        self.stems[stem].metadata.metadata().row_group(group).num_rows() as u64
    }

    fn rows(&self) -> u64 {
        self.stems.iter().map(|stem| stem.metadata.metadata().file_metadata().num_rows() as u64).sum()
    }

    fn read(&self, stem: usize, group: usize, columns: &[&str]) -> Result<RecordBatch> {
        const NEAR: u64 = 1 << 18;
        let Stem { address, size, metadata: opened } = &self.stems[stem];
        let schema = opened.parquet_schema();
        let mask = ProjectionMask::columns(schema, columns.iter().copied());
        let described = opened.metadata().row_group(group);
        let mut wanted: Vec<(u64, u64)> = (0..described.num_columns())
            .filter(|&leaf| mask.leaf_included(leaf))
            .map(|leaf| described.column(leaf).byte_range())
            .collect();
        wanted.sort_unstable();
        let mut merged: Vec<(u64, u64)> = Vec::new();
        for (first, length) in wanted {
            match merged.last_mut() {
                Some((start, whole)) if first <= *start + *whole + NEAR => *whole = first + length - *start,
                _ => merged.push((first, length)),
            }
        }
        let read =
            |(first, length): (u64, u64)| Ok((first, address.read(&self.agent, first, usize::try_from(length)?)?));
        let pieces = merged.into_iter().map(read).collect::<Result<_>>()?;
        let ranges = Ranges { size: *size, pieces };
        let batches = ParquetRecordBatchReaderBuilder::new_with_metadata(ranges, opened.clone())
            .with_projection(mask)
            .with_row_groups(vec![group])
            .with_batch_size(usize::try_from(described.num_rows())?)
            .build()?
            .collect::<Result<Vec<_>, _>>()?;
        Ok(concat_batches(&batches[0].schema(), &batches)?)
    }
}

/// The wiki of a document and its page, the parts of a key that outlive a revision.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
struct Page {
    wiki: u16,
    page: u32,
}

/// The fields of a 16-byte document or entity key, whose collection and page come first.
fn page_of(key: u128) -> Page {
    Page { wiki: (key >> 112) as u16, page: (key >> 80) as u32 }
}

#[derive(Clone, Copy)]
struct Link {
    start: usize,
    end: usize,
    section: usize,
    target: u128,
}

struct Document<'a> {
    key: u128,
    title: &'a str,
    /// The number of the Wikidata item, zero for none.
    item: u32,
    text: &'a str,
    sections: Vec<Section<'a>>,
    links: Vec<Link>,
}

const DOCUMENT_COLUMNS: [&str; 6] = ["key", "title", "entity", "text", "sections", "links"];

fn key_at(keys: &FixedSizeBinaryArray, row: usize) -> u128 {
    if keys.is_null(row) { 0 } else { u128::from_be_bytes(keys.value(row).try_into().unwrap()) }
}

fn field<'a>(array: &'a StructArray, name: &str) -> &'a dyn Array {
    array.column_by_name(name).expect("a field of USearchWiki's schema")
}

/// The documents of a batch that has `DOCUMENT_COLUMNS`, with the links that stand in the text and
/// reach a document.
fn documents(batch: &RecordBatch) -> Vec<Document<'_>> {
    let column = |name| batch.column_by_name(name).expect("a column of USearchWiki's schema");
    let (keys, items) = (column("key").as_fixed_size_binary(), column("entity").as_fixed_size_binary());
    let titles: &StringArray = column("title").as_string();
    let texts = column("text").as_string::<i64>();
    let (sections, links) = (column("sections").as_list::<i32>(), column("links").as_list::<i32>());
    let (section, link) = (sections.values().as_struct(), links.values().as_struct());
    let headings = field(section, "heading").as_string::<i32>();
    let levels = field(section, "level").as_primitive::<UInt8Type>();
    let number = |array: &'_ StructArray, name: &str| field(array, name).as_primitive::<UInt32Type>().clone();
    let (starts, ends) = (number(section, "start"), number(section, "end"));
    let spans = field(link, "span").as_struct();
    let (span_starts, span_ends) = (number(spans, "start"), number(spans, "end"));
    let places = field(link, "section").as_primitive::<UInt16Type>();
    let targets = field(link, "target").as_fixed_size_binary();

    let document = |row: usize| {
        let text = if texts.is_null(row) { "" } else { texts.value(row) };
        let section_range = sections.value_offsets()[row] as usize..sections.value_offsets()[row + 1] as usize;
        let link_range = links.value_offsets()[row] as usize..links.value_offsets()[row + 1] as usize;
        Document {
            key: key_at(keys, row),
            title: titles.value(row).trim(),
            item: page_of(key_at(items, row)).page,
            text,
            sections: section_range
                .map(|at| Section {
                    heading: if headings.is_null(at) { "" } else { headings.value(at).trim() },
                    level: levels.value(at),
                    text: text.get(starts.value(at) as usize..ends.value(at) as usize).unwrap_or_default(),
                })
                .collect(),
            links: link_range
                .filter(|&at| spans.is_valid(at) && targets.is_valid(at) && places.is_valid(at))
                .map(|at| Link {
                    start: span_starts.value(at) as usize,
                    end: span_ends.value(at) as usize,
                    section: places.value(at) as usize,
                    target: key_at(targets, at),
                })
                .collect(),
        }
    };
    (0..batch.num_rows()).map(document).collect()
}

/// The keys of a batch and the names of the wikis they belong to.
fn keys_and_wikis(batch: &RecordBatch) -> (Vec<u128>, Vec<(u16, String)>) {
    let keys = batch.column_by_name("key").expect("a key").as_fixed_size_binary();
    let keys: Vec<_> = (0..batch.num_rows()).map(|row| key_at(keys, row)).collect();
    let names = arrow::compute::cast(
        batch.column_by_name("collection").expect("a collection"),
        &arrow::datatypes::DataType::Utf8,
    );
    let names = names.expect("a dictionary of names");
    let names = names.as_string::<i32>();
    let mut wikis: Vec<_> =
        keys.iter().zip(names.iter()).map(|(&key, name)| (page_of(key).wiki, name.unwrap_or_default())).collect();
    wikis.sort_unstable();
    wikis.dedup();
    (keys, wikis.into_iter().map(|(wiki, name)| (wiki, name.trim_end_matches("wiki").to_string())).collect())
}

/// The row width of the model, less the prefix every passage gets.
const PASSAGE_BYTES: usize = 4096 - "passage: ".len();
const OTHER_SECTIONS: usize = 2;

/// The least prose of a section and of an article, in bytes.
#[derive(Clone, Copy)]
struct Floors {
    section: usize,
    article: usize,
}

impl Floors {
    /// Small editions keep shorter texts, since most of their articles are short.
    fn for_edition(documents: usize) -> Self {
        if documents < 10_000 { Self { section: 60, article: 60 } } else { Self { section: 200, article: 400 } }
    }
}

#[derive(Clone, Copy)]
struct Section<'a> {
    heading: &'a str,
    /// The number of `#` before the heading, zero for the lead.
    level: u8,
    text: &'a str,
}

struct SectionRow {
    /// The section's place in the article, zero for the lead.
    section: u16,
    query: String,
    passage: String,
    other_sections: Vec<String>,
}

fn ends_sentence(letter: char) -> bool {
    matches!(letter, '.' | '!' | '?' | '…' | '؟' | '۔' | '।' | '॥' | '။' | '።' | '։' | '។' | '།' | '。' | '！' | '？')
}

/// The end of the last sentence, where a Latin stop needs a space after it, unlike a Chinese one.
fn last_sentence_end(text: &str) -> usize {
    let mut following = Some(' ');
    for (at, letter) in text.char_indices().rev() {
        let is_wide = matches!(letter, '。' | '！' | '？');
        if ends_sentence(letter) && (is_wide || following.is_none_or(char::is_whitespace)) {
            return at + letter.len_utf8();
        }
        following = Some(letter);
    }
    0
}

/// The text up to its last paragraph end that fits, else its last sentence end, else its last word.
fn cut(text: &str) -> &str {
    if text.len() <= PASSAGE_BYTES {
        return text;
    }
    let head = &text[..text.floor_char_boundary(PASSAGE_BYTES)];
    [head.rfind('\n').unwrap_or(0), last_sentence_end(head), head.rfind(' ').unwrap_or(0)]
        .into_iter()
        .find(|end| end * 2 > head.len())
        .map_or(head, |end| head[..end].trim_end())
}

fn is_list_item(line: &str) -> bool {
    let line = line.trim_start();
    let marked = line.strip_prefix(['-', '*', '+', '•']).or_else(|| {
        let rest = line.trim_start_matches(char::is_numeric);
        (rest.len() < line.len()).then(|| rest.strip_prefix(['.', ')'])).flatten()
    });
    marked.is_some_and(|rest| rest.starts_with(char::is_whitespace))
}

fn is_table_row(line: &str) -> bool {
    line.trim_start().starts_with('|') || line.trim_end().ends_with('|')
}

fn is_footnote(line: &str) -> bool {
    let line = line.trim_start();
    let numbered = line.trim_start_matches(char::is_numeric);
    let rest = if numbered.len() < line.len() { numbered.strip_prefix('.').unwrap_or(line) } else { line };
    rest.trim_start().starts_with(['↑', '^'])
}

/// Copies a line without its footnote marks, such as `[3]` and `[note 1]`.
fn push_without_marks(line: &str, out: &mut String) {
    let mut rest = line;
    while let Some(open) = rest.find('[') {
        let inside = &rest[open + 1..];
        let name =
            inside.char_indices().take(13).find(|(_, letter)| letter.is_numeric() || matches!(letter, '[' | ']'));
        let number = name.map_or("", |(at, _)| &inside[at..]);
        let after = number.trim_start_matches(char::is_numeric);
        let digits = number[..number.len() - after.len()].chars().count();
        out.push_str(&rest[..open]);
        if (1..=3).contains(&digits) && after.starts_with(']') {
            rest = &after[1..];
        } else {
            out.push('[');
            rest = inside;
        }
    }
    out.push_str(rest);
}

/// A section's text without its heading, tables and footnotes, or nothing when it is brief or
/// mostly a list.
fn prose(section: Section, floors: Floors) -> Option<String> {
    let (mut kept, mut listed) = (String::with_capacity(section.text.len().min(2 * PASSAGE_BYTES)), 0);
    let body =
        section.text.strip_prefix('#').map_or(section.text, |rest| rest.split_once('\n').map_or("", |halves| halves.1));
    let mut clean = String::new();
    for line in body.lines().filter(|line| !is_table_row(line) && !is_footnote(line)) {
        clean.clear();
        push_without_marks(line, &mut clean);
        let clean = clean.trim();
        // A page's edit links and image captions come before the first sentence of its lead.
        let is_remnant = section.level == 0 && kept.is_empty() && clean.len() < 100 && last_sentence_end(clean) == 0;
        if clean.is_empty() || is_remnant && floors.section >= 100 {
            continue;
        }
        listed += if is_list_item(clean) { clean.len() } else { 0 };
        if !kept.is_empty() {
            kept.push('\n');
        }
        kept.push_str(clean);
    }
    let told = kept.len() - listed;
    if told < floors.section || told < listed {
        return None;
    }
    kept.truncate(cut(&kept).len());
    Some(kept)
}

/// The headings from the outermost one down to each section, as indices.
fn paths(sections: &[Section]) -> Vec<Vec<usize>> {
    let mut open: Vec<usize> = Vec::new();
    let descend = |at: usize| {
        open.retain(|&above| sections[above].level < sections[at].level);
        open.push(at);
        open.clone()
    };
    (0..sections.len()).map(descend).collect()
}

/// Every section of an article as a row, the lead first and the others in the order of a hash.
///
/// The lead answers a bare title, and has no negatives, since a title fits every section. The
/// others never take the lead, a neighbour, or a section above or below theirs, which tell parts of
/// the same story.
fn section_rows(title: &str, sections: &[Section], proses: &[Option<String>], seed: u64) -> Vec<SectionRow> {
    let paths = paths(sections);
    let mut others: Vec<usize> = (0..sections.len())
        .filter(|&at| proses[at].is_some() && sections[at].level > 0 && !sections[at].heading.is_empty())
        .collect();
    others.sort_by_key(|&at| sz::hash_with_seed((at as u64).to_le_bytes(), seed));
    let text = |at: usize| proses[at].as_deref().unwrap_or_default();
    let mut rows = Vec::new();
    if sections.first().is_some_and(|lead| lead.level == 0) && !text(0).is_empty() {
        let (query, passage) = (title.to_string(), text(0).to_string());
        rows.push(SectionRow { section: 0, query, passage, other_sections: Vec::new() });
    }
    for (turn, &at) in others.iter().enumerate() {
        let is_apart = |&other: &usize| {
            other.abs_diff(at) > 1
                && !paths[at].contains(&other)
                && !paths[other].contains(&at)
                && text(other) != text(at)
        };
        // Each row looks on from its own turn, so that an article's negatives are not all the same
        // two.
        let following = others[turn..].iter().chain(&others[..turn]).copied();
        let headings = paths[at].iter().filter(|&&step| sections[step].level > 0).map(|&step| sections[step].heading);
        rows.push(SectionRow {
            section: at as u16,
            query: std::iter::once(title).chain(headings).collect::<Vec<_>>().join(": "),
            passage: text(at).to_string(),
            other_sections: following.filter(is_apart).take(OTHER_SECTIONS).map(|at| text(at).into()).collect(),
        });
    }
    rows
}

/// The reason that marks the last documents of the shuffle, which no graph of USearchWiki indexes
/// either.
const HELD_OUT: &str = "usearchwiki-held-out";

#[derive(Args)]
pub struct HoldOut {
    /// The main files of USearchWiki: a folder or an `s3://` prefix.
    #[arg(long)]
    source: String,
    #[arg(long)]
    profile: Option<String>,
    /// Articles that hold test passages, as `language`, `article` and `test`, the article a page ID
    /// or a title.
    #[arg(long)]
    tested: PathBuf,
    /// How many documents at the end of the shuffle to hold out.
    #[arg(long, default_value_t = 10_000)]
    count: u64,
    #[arg(long)]
    out: PathBuf,
}

pub fn hold_out(arguments: &HoldOut, pool: &mut fu::ThreadPool) -> Result<()> {
    let source = Wiki::open(&arguments.source, arguments.profile.as_deref(), pool)?;
    let first = source.rows() - arguments.count;
    let mut lines = std::fs::read_to_string(&arguments.tested)?;
    for (stem, group, first_row) in source.groups() {
        let next = first_row + source.group_rows(stem, group);
        if next <= first {
            continue;
        }
        let (keys, wikis) = keys_and_wikis(&source.read(stem, group, &["key", "collection"])?);
        let names: HashMap<_, _> = wikis.into_iter().collect();
        for key in &keys[usize::try_from(first.saturating_sub(first_row))?..] {
            let Page { wiki, page } = page_of(*key);
            writeln!(lines, "{}\t{page}\t{HELD_OUT}", names[&wiki])?;
        }
    }
    std::fs::write(&arguments.out, lines)?;
    Ok(())
}

/// The articles of one edition that stay out of training.
#[derive(Default)]
struct Exclusion {
    held_out: HashSet<u32>,
    pages: HashSet<u32>,
    titles: HashSet<String>,
}

impl Exclusion {
    fn load(path: &Path) -> Result<HashMap<String, Self>> {
        let mut editions: HashMap<String, Self> = HashMap::new();
        for line in std::fs::read_to_string(path)?.lines().skip(1) {
            let mut fields = line.split('\t');
            let (Some(edition), Some(article), Some(reason)) = (fields.next(), fields.next(), fields.next()) else {
                bail!("{line:?} has no three fields");
            };
            let edition = editions.entry(edition.into()).or_default();
            if reason == HELD_OUT {
                edition.held_out.insert(article.parse()?);
                continue;
            }
            // A number may be a page or the title of an article about a year.
            article.parse().ok().map(|page| edition.pages.insert(page));
            edition.titles.insert(article.into());
        }
        Ok(editions)
    }

    fn is_held_out(&self, page: u32) -> bool {
        self.held_out.contains(&page)
    }

    fn is_tested(&self, page: u32, title: &str) -> bool {
        self.pages.contains(&page) || self.titles.contains(title)
    }
}

#[derive(Clone, Copy)]
struct Lead {
    key: u128,
    item: u32,
    is_held_out: bool,
    title: u16,
    text: u16,
    first: u64,
}

impl Lead {
    fn page(&self) -> u32 {
        page_of(self.key).page
    }
}

struct LeadWriter {
    path: PathBuf,
    file: BufWriter<File>,
    size: u64,
    leads: Vec<Lead>,
}

/// Leads sorted by page.
struct Leads {
    texts: Mmap,
    by_page: Vec<Lead>,
}

impl LeadWriter {
    fn new(path: &Path) -> Result<Self> {
        Ok(Self { path: path.into(), file: BufWriter::new(File::create(path)?), size: 0, leads: Vec::new() })
    }

    fn push(&mut self, key: u128, item: u32, is_held_out: bool, title: &str, text: &str) -> Result<()> {
        self.file.write_all(title.as_bytes())?;
        self.file.write_all(text.as_bytes())?;
        let (title, text) = (u16::try_from(title.len())?, u16::try_from(text.len())?);
        self.leads.push(Lead { key, item, is_held_out, title, text, first: self.size });
        self.size += u64::from(title) + u64::from(text);
        Ok(())
    }

    fn finish(mut self) -> Result<Leads> {
        self.file.flush()?;
        self.leads.sort_unstable_by_key(Lead::page);
        // SAFETY: nothing else writes to this program's scratch file.
        let texts = unsafe { Mmap::map(&File::open(&self.path)?)? };
        Ok(Leads { texts, by_page: self.leads })
    }
}

impl Leads {
    fn find(&self, page: u32) -> Option<u32> {
        self.by_page.binary_search_by_key(&page, Lead::page).ok().map(|at| at as u32)
    }

    /// The title and the text of a lead.
    fn texts(&self, at: u32) -> (&str, &str) {
        let lead = self.by_page[at as usize];
        let title = lead.first as usize;
        let text = title + lead.title as usize;
        let read = |range| std::str::from_utf8(&self.texts[range]).expect("a text this program wrote");
        (read(title..text), read(text..text + lead.text as usize))
    }
}

/// Languages of one subject side by side, few enough to leave a batch mostly unrelated pairs.
const LANGUAGES_TOGETHER: usize = 8;

/// The wiki of a lead and its place among the wiki's leads.
type Place = (u16, u32);

fn draw(item: u32, salt: u64) -> u64 {
    sz::hash_with_seed(item.to_le_bytes(), salt)
}

/// Up to `rows` leads, from the subjects most editions cover, in groups of up to eight languages.
///
/// A loader reads whole row groups, so only rows laid together can meet in a batch. The subjects
/// covered most hold about as many leads of a small language as of a large one, and no lead is
/// taken twice.
fn arrange(editions: &[Option<Leads>], rows: usize) -> Vec<Place> {
    let mut leads: Vec<(u32, Place)> = Vec::new();
    for (wiki, edition) in editions.iter().enumerate() {
        let Some(edition) = edition else { continue };
        let named = edition.by_page.iter().enumerate().filter(|(_, lead)| lead.item != 0 && !lead.is_held_out);
        leads.extend(named.map(|(at, lead)| (lead.item, (wiki as u16, at as u32))));
    }
    leads.sort_unstable();
    leads.dedup_by_key(|lead| (lead.0, lead.1.0));
    let mut subjects: Vec<_> = leads.chunk_by(|a, b| a.0 == b.0).filter(|same| same.len() > 1).collect();
    subjects.sort_by_key(|same| (std::cmp::Reverse(same.len()), draw(same[0].0, 0)));
    let mut taken = 0;
    let mut groups: Vec<(u64, Vec<Place>)> = Vec::new();
    for same in subjects {
        if taken >= rows {
            break;
        }
        taken += same.len();
        let mut places: Vec<Place> = same.iter().map(|&(_, place)| place).collect();
        places.sort_by_key(|place| draw(same[0].0, 1 + u64::from(place.0)));
        let count = places.len().div_ceil(LANGUAGES_TOGETHER);
        for part in 0..count {
            // Even parts, so that nine languages make five and four instead of leaving one alone.
            let range = part * places.len() / count..(part + 1) * places.len() / count;
            groups.push((draw(same[0].0, u64::MAX - part as u64), places[range].to_vec()));
        }
    }
    groups.sort_unstable();
    groups.into_iter().flat_map(|(_, places)| places).take(rows).collect()
}

/// The least share of the links with the same words that reach the article they are a query for.
const LEAST_SHARE: f64 = 0.5;
const WORDS_PER_ARTICLE: usize = 3;
const OTHER_LEADS: usize = 2;
const MOST_WORD_BYTES: usize = 200;

/// Appends the links of a document's prose to a spill, each as the page it reaches, a length and
/// the words.
fn spill(document: &Document, proses: &[Option<String>], spill: &mut Vec<u8>) {
    let own = page_of(document.key);
    for link in &document.links {
        let (target, Some(words)) = (page_of(link.target), document.text.get(link.start..link.end)) else { continue };
        let words = words.trim();
        let is_told = proses.get(link.section).is_some_and(Option::is_some);
        if !is_told || target.wiki != own.wiki || target == own || words.len() > MOST_WORD_BYTES {
            continue;
        }
        let line = document.text[..link.start].rfind('\n').map_or(0, |end| end + 1);
        let line = &document.text[line..link.end];
        if is_table_row(line) || is_list_item(line) || words.contains('\n') || !words.contains(char::is_alphabetic) {
            continue;
        }
        spill.extend(target.page.to_le_bytes());
        spill.push(words.len() as u8);
        spill.extend(words.as_bytes());
    }
}

/// How the words of a link relate to the title of the article it reaches.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Likeness {
    /// The title, but for case, punctuation and a qualifier in brackets.
    Same,
    /// A part of the title, or more than it.
    Part,
    Other,
}

fn letters(text: &str) -> String {
    text.chars().flat_map(char::to_lowercase).filter(|letter| letter.is_alphanumeric()).collect()
}

fn likeness(words: &str, title: &str) -> Likeness {
    let (words, whole, bare) = (letters(words), letters(title), letters(title.split(" (").next().unwrap_or(title)));
    if words == whole || words == bare {
        Likeness::Same
    } else if whole.contains(&words) || words.contains(&bare) && !bare.is_empty() {
        Likeness::Part
    } else {
        Likeness::Other
    }
}

/// Words as a query, the article most of their links reach, and other articles they reach
/// elsewhere.
struct Query {
    words: Box<str>,
    target: u32,
    others: Vec<u32>,
    links: u32,
    likeness: Likeness,
}

/// Links and queries by likeness to the title, before the selection.
#[derive(Default, Clone, Copy)]
struct Likenesses {
    links: [u64; 3],
    queries: [u64; 3],
}

/// The queries of one edition from its spilled links, in the order of a hash.
///
/// Words that repeat a title say no more than the row of the lead itself, so they stay only where
/// they also reach other articles, and fill at most `title_share` of the rows.
fn queries(
    path: &Path,
    leads: &Leads,
    least_links: u32,
    title_share: f64,
    pool: &mut fu::ThreadPool,
) -> Result<(Vec<Query>, Likenesses)> {
    let file = File::open(path)?;
    if file.metadata()?.len() == 0 {
        return Ok(Default::default());
    }
    // SAFETY: nothing else writes to this program's scratch file.
    let spilled = unsafe { Mmap::map(&file)? };
    let (mut links, mut at) = (Vec::new(), 0);
    let words_at = |at: usize| &spilled[at + 5..at + 5 + spilled[at + 4] as usize];
    while at < spilled.len() {
        let words = words_at(at);
        links.push((sz::hash(words), u32::from_le_bytes(spilled[at..at + 4].try_into()?), at));
        at += 5 + words.len();
    }
    links.sort_unstable();
    let query = |links: &[(u64, u32, usize)]| {
        let mut reached: Vec<_> =
            links.chunk_by(|a, b| a.1 == b.1).map(|same| (same.len() as u32, same[0].1)).collect();
        reached.sort_by_key(|&(count, page)| (std::cmp::Reverse(count), page));
        let target = leads.find(reached[0].1)?;
        if reached[0].0 < least_links || f64::from(reached[0].0) < LEAST_SHARE * links.len() as f64 {
            return None;
        }
        let words = std::str::from_utf8(words_at(links[0].2)).expect("words this program wrote");
        let is_ambiguous = reached.get(1).is_some_and(|second| second.0 == reached[0].0);
        let is_held_out = leads.by_page[target as usize].is_held_out;
        let trains = |at: &u32| is_held_out || !leads.by_page[*at as usize].is_held_out;
        let others = reached[1..].iter().filter_map(|&(_, page)| leads.find(page)).filter(trains).take(OTHER_LEADS);
        (!is_ambiguous).then(|| Query {
            words: words.into(),
            target,
            others: others.collect(),
            links: reached[0].0,
            likeness: likeness(words, leads.texts(target).0),
        })
    };
    let mut queries: Vec<_> = {
        let words: Vec<_> = links.chunk_by(|a, b| a.0 == b.0).collect();
        let tasks: Vec<_> = words.chunks(1 << 12).collect();
        let found =
            map_in_order(pool, tasks.len(), |at| tasks[at].iter().filter_map(|links| query(links)).collect::<Vec<_>>());
        found?.into_iter().flatten().collect()
    };
    drop(links);
    let mut likenesses = Likenesses::default();
    for query in &queries {
        likenesses.links[query.likeness as usize] += u64::from(query.links);
        likenesses.queries[query.likeness as usize] += 1;
    }
    queries.retain(|query| query.likeness != Likeness::Same || !query.others.is_empty());
    queries.sort_by_key(|query| (query.target, query.likeness == Likeness::Same, std::cmp::Reverse(query.links)));
    let mut queries: Vec<_> = {
        let (mut last, mut taken) = (u32::MAX, 0);
        let is_kept = |query: &Query| {
            taken = if query.target == last { taken + 1 } else { 1 };
            last = query.target;
            taken <= WORDS_PER_ARTICLE
        };
        queries.into_iter().filter(is_kept).collect()
    };
    queries.sort_by_cached_key(|query| sz::hash(query.words.as_bytes()));
    let told = queries.iter().filter(|query| query.likeness != Likeness::Same).count();
    let (mut titles, most) = (0, (told as f64 * title_share / (1.0 - title_share)) as usize);
    queries.retain(|query| {
        titles += usize::from(query.likeness == Likeness::Same);
        query.likeness != Likeness::Same || titles <= most
    });
    Ok((queries, likenesses))
}

const SHARD_ROWS: usize = 100_000;
const GROUP_ROWS: usize = 4_000;

struct PairRow {
    query: String,
    passage: String,
    others: Vec<String>,
    /// Rows of one item mean the same, so training attracts them to each other.
    item: u128,
    /// Rows of one source are about one subject, and never repel each other.
    source: u128,
    document: u128,
    detail: u32,
}

/// One set's folder, and the names of the columns that differ between sets.
#[derive(Clone)]
struct Set {
    folder: PathBuf,
    others: Option<&'static str>,
    detail: &'static str,
}

#[derive(Clone, Copy, Default)]
struct Written {
    rows: usize,
    others: usize,
    shards: usize,
    bytes: u64,
}

impl std::ops::AddAssign for Written {
    fn add_assign(&mut self, more: Self) {
        self.rows += more.rows;
        self.others += more.others;
        self.shards += more.shards;
        self.bytes += more.bytes;
    }
}

/// What an article is about: its Wikidata item, under a key laid out like a document's, or itself
/// without one.
fn subject(document: u128, entity: u32) -> u128 {
    if entity == 0 { document } else { 0xFFFF << 112 | u128::from(entity) << 80 | 0x8000 << 64 | 0x8000 << 48 }
}

fn pair_batch(set: &Set, rows: &[&PairRow]) -> Result<RecordBatch> {
    let text =
        |of: fn(&PairRow) -> &str| Arc::new(StringArray::from_iter_values(rows.iter().map(|row| of(row)))) as ArrayRef;
    let mut columns = vec![("query", text(|row| &row.query)), ("passage", text(|row| &row.passage))];
    if let Some(name) = set.others {
        let element = Field::new("element", DataType::Utf8, true);
        let mut lists = ListBuilder::new(StringBuilder::new()).with_field(element);
        for row in rows {
            row.others.iter().for_each(|other| lists.values().append_value(other));
            lists.append(true);
        }
        columns.push((name, Arc::new(lists.finish())));
    }
    let mut push = |name, of: fn(&PairRow) -> u128| {
        let keys = FixedSizeBinaryArray::try_from_iter(rows.iter().map(|row| of(row).to_be_bytes()));
        columns.push((name, Arc::new(keys.unwrap_or_else(|_| FixedSizeBinaryArray::new_null(16, 0)))));
    };
    push("item", |row| row.item);
    push("source", |row| row.source);
    push("document", |row| row.document);
    columns.push((set.detail, Arc::new(UInt32Array::from_iter_values(rows.iter().map(|row| row.detail)))));
    let field = |(name, column): &(&str, ArrayRef)| {
        Field::new(*name, column.data_type().clone(), !matches!(*name, "item" | "source"))
    };
    let fields: Vec<_> = columns.iter().map(field).collect();
    Ok(RecordBatch::try_new(Arc::new(Schema::new(fields)), columns.into_iter().map(|(_, column)| column).collect())?)
}

/// Writes one shard, `<subset>-<number>.parquet`, whole or not at all.
fn write_pair_shard(set: &Set, subset: &str, shard: usize, rows: &[&PairRow]) -> Result<Written> {
    let path = set.folder.join(format!("{subset}-{shard:05}.parquet"));
    fs::create_dir_all(&set.folder)?;
    let partial = path.with_extension("partial");
    let mut writer =
        parquet_and_tar_shards::writer(File::create(&partial)?, pair_batch(set, &[])?.schema(), GROUP_ROWS)?;
    for group in rows.chunks(GROUP_ROWS) {
        writer.write(&pair_batch(set, group)?)?;
    }
    writer.close()?;
    fs::rename(&partial, &path)?;
    let others = rows.iter().filter(|row| !row.others.is_empty()).count();
    Ok(Written { rows: rows.len(), others, shards: 1, bytes: Path::new(&path).metadata()?.len() })
}

/// Writes shards of rows that are made on demand, a few shards at a time.
fn write_pair_shards<Item: Sync>(
    set: &Set,
    subset: &str,
    items: &[Item],
    row: impl Fn(&Item) -> PairRow + Sync,
    pool: &mut fu::ThreadPool,
) -> Result<Written> {
    let mut written = vec![Written::default(); pool.threads_count()];
    for (batch, items) in items.chunks(16 * SHARD_ROWS).enumerate() {
        let by_shard: Vec<&[Item]> = items.chunks(SHARD_ROWS).collect();
        try_fold(pool, by_shard.len(), &mut written, |written, shard| {
            let rows: Vec<_> = by_shard[shard].iter().map(&row).collect();
            *written += write_pair_shard(set, subset, 16 * batch + shard, &rows.iter().collect::<Vec<_>>())?;
            Ok(())
        })?;
    }
    Ok(written.into_iter().fold(Written::default(), |mut all, own| {
        all += own;
        all
    }))
}

#[derive(Args)]
pub struct Export {
    /// The main files of USearchWiki: a folder or an `s3://` prefix.
    #[arg(long)]
    source: String,
    #[arg(long)]
    profile: Option<String>,
    /// The list that `hold-out` writes.
    #[arg(long)]
    exclude: PathBuf,
    #[arg(long)]
    out_root: PathBuf,
    /// A folder for the leads and links between the passes, removed at the end.
    #[arg(long)]
    scratch: PathBuf,
    /// Reads only the first files, each a sample of all languages.
    #[arg(long, default_value_t = usize::MAX)]
    files: usize,
    /// Rows of the aligned set, from the subjects most languages cover.
    #[arg(long, default_value_t = 10_000_000)]
    aligned_rows: usize,
    /// The least links of the same words to one article.
    #[arg(long, default_value_t = 2)]
    least_links: u32,
    /// The largest share of link words that repeat the article's title.
    #[arg(long, default_value_t = 0.1)]
    title_share: f64,
    #[arg(long, default_value_t = 256)]
    pub threads: usize,
}

/// What one article gives to the sets.
struct Found {
    key: u128,
    title: String,
    item: u32,
    is_held_out: bool,
    rows: Vec<SectionRow>,
}

#[derive(Default)]
struct Harvest {
    found: Vec<Found>,
    links: Vec<u8>,
    read: usize,
    excluded: usize,
}

struct Edition {
    name: String,
    floors: Floors,
    exclusion: Exclusion,
    rows: Vec<PairRow>,
    tests: Vec<PairRow>,
    seen: HashSet<u64>,
    leads: LeadWriter,
    links: BufWriter<File>,
    read: usize,
    excluded: usize,
    repeated: usize,
    sections: Written,
    held_out: Written,
}

/// The document's key with its section set, as USearchWiki names a section.
fn section_key(document: u128, section: u16) -> u128 {
    document | u128::from(section) << 22
}

/// The editions by the number that opens their documents' keys.
type Editions = Vec<Option<Edition>>;

impl Edition {
    fn take(&mut self, harvest: Harvest, train: &Set) -> Result<()> {
        self.read += harvest.read;
        self.excluded += harvest.excluded;
        self.links.write_all(&harvest.links)?;
        for Found { key, title, item, is_held_out, rows } in harvest.found {
            for row in rows {
                if !self.seen.insert(sz::hash(&row.passage)) {
                    self.repeated += 1;
                    continue;
                }
                let is_lead = row.section == 0;
                if is_lead {
                    self.leads.push(key, item, is_held_out, &title, &row.passage)?;
                }
                let row = PairRow {
                    query: row.query,
                    passage: row.passage,
                    others: row.other_sections,
                    item: if is_lead { subject(key, item) } else { section_key(key, row.section) },
                    source: subject(key, item),
                    document: key,
                    detail: u32::from(row.section),
                };
                if is_held_out { self.tests.push(row) } else { self.rows.push(row) }
            }
            if self.rows.len() >= SHARD_ROWS {
                self.write_shard(train)?;
            }
        }
        Ok(())
    }

    /// Shuffles the rows at hand, which keeps the sections of one article apart, and writes them.
    fn write_shard(&mut self, set: &Set) -> Result<()> {
        let mut rows = std::mem::take(&mut self.rows);
        rows.sort_by_cached_key(|row| sz::hash(row.item.to_be_bytes()));
        self.sections += write_pair_shard(set, &self.name, self.sections.shards, &rows.iter().collect::<Vec<_>>())?;
        Ok(())
    }
}

/// One row group's articles by edition.
fn harvest(source: &Wiki, editions: &Editions, stem: usize, group: usize) -> Result<HashMap<u16, Harvest>> {
    let batch = source.read(stem, group, &DOCUMENT_COLUMNS)?;
    let mut harvests: HashMap<u16, Harvest> = HashMap::new();
    for document in documents(&batch) {
        let Page { wiki, page } = page_of(document.key);
        let edition = editions[wiki as usize].as_ref().expect("an edition the first pass named");
        let harvest = harvests.entry(wiki).or_default();
        harvest.read += 1;
        if edition.exclusion.is_tested(page, document.title) {
            harvest.excluded += 1;
            continue;
        }
        let proses: Vec<_> = document.sections.iter().map(|&section| prose(section, edition.floors)).collect();
        if proses.iter().flatten().map(String::len).sum::<usize>() < edition.floors.article {
            continue;
        }
        let is_held_out = edition.exclusion.is_held_out(page);
        if !is_held_out {
            spill(&document, &proses, &mut harvest.links);
        }
        let rows = section_rows(document.title, &document.sections, &proses, document.key as u64 ^ u64::from(page));
        harvest.found.push(Found {
            key: document.key,
            title: document.title.into(),
            item: document.item,
            is_held_out,
            rows,
        });
    }
    Ok(harvests)
}

/// Counts the documents of every edition, and opens its scratch files.
fn open_editions(source: &Wiki, arguments: &Export, pool: &mut fu::ThreadPool) -> Result<Editions> {
    let groups = source.groups();
    let count = |at: usize| -> Result<BTreeMap<u16, (usize, String)>> {
        let (stem, group, _) = groups[at];
        let (keys, names) = keys_and_wikis(&source.read(stem, group, &["key", "collection"])?);
        let mut counts: BTreeMap<u16, (usize, String)> =
            names.into_iter().map(|(wiki, name)| (wiki, (0, name))).collect();
        keys.iter().for_each(|&key| counts.get_mut(&page_of(key).wiki).expect("a named wiki").0 += 1);
        Ok(counts)
    };
    let mut counts: BTreeMap<u16, (usize, String)> = BTreeMap::new();
    for part in map_in_order(pool, groups.len(), count)? {
        let part = part?;
        for (wiki, (count, name)) in part {
            counts.entry(wiki).or_insert((0, name)).0 += count;
        }
    }
    let mut exclusions = Exclusion::load(&arguments.exclude)?;
    let mut editions = Editions::new();
    for (wiki, (count, name)) in counts {
        editions.resize_with(wiki as usize + 1, || None);
        editions[wiki as usize] = Some(Edition {
            floors: Floors::for_edition(count),
            exclusion: exclusions.remove(&name).unwrap_or_default(),
            rows: Vec::new(),
            tests: Vec::new(),
            seen: HashSet::new(),
            leads: LeadWriter::new(&arguments.scratch.join(format!("{name}.leads")))?,
            links: BufWriter::new(File::create(arguments.scratch.join(format!("{name}.links")))?),
            read: 0,
            excluded: 0,
            repeated: 0,
            sections: Written::default(),
            held_out: Written::default(),
            name,
        });
    }
    if let Some(unknown) = exclusions.keys().next() {
        bail!("the exclusion names {unknown}, which is no edition");
    }
    Ok(editions)
}

fn used(folder: &Path) -> u64 {
    std::fs::read_dir(folder)
        .map_or(0, |entries| entries.flatten().filter_map(|entry| entry.metadata().ok()).map(|file| file.len()).sum())
}

pub fn export(arguments: &Export, pool: &mut fu::ThreadPool) -> Result<()> {
    let start = Instant::now();
    let set = |name: &str, split: &str, others, detail| Set {
        folder: arguments.out_root.join(name).join("v1").join(split),
        others,
        detail,
    };
    let sections = |split| set("wikipedia-sections", split, Some("other_sections"), "section");
    let anchors = |split| set("wikipedia-anchors", split, Some("other_leads"), "links");
    std::fs::create_dir_all(&arguments.scratch)?;
    let source = Wiki::open(&arguments.source, arguments.profile.as_deref(), pool)?;
    let mut editions = open_editions(&source, arguments, pool)?;
    eprintln!("{} documents of {} editions, {:?}", source.rows(), editions.iter().flatten().count(), start.elapsed());

    let groups: Vec<_> = source.groups().into_iter().filter(|group| group.0 < arguments.files).collect();
    let batches: Vec<_> = groups.chunks(2 * arguments.threads).collect();
    for (at, batch) in batches.iter().enumerate() {
        let harvests = map_in_order(pool, batch.len(), |at| harvest(&source, &editions, batch[at].0, batch[at].1))?;
        let mut by_edition: Vec<Vec<Harvest>> = Vec::new();
        by_edition.resize_with(editions.len(), Vec::new);
        for part in harvests {
            let part = part?;
            part.into_iter().for_each(|(wiki, harvest)| by_edition[wiki as usize].push(harvest));
        }
        let mut work: Vec<_> = editions.iter_mut().zip(by_edition).collect();
        try_for_each_mut(pool, &mut work, |(edition, harvests)| {
            let Some(edition) = edition else { return Ok(()) };
            std::mem::take(harvests).into_iter().try_for_each(|harvest| edition.take(harvest, &sections("train")))
        })?;
        if at % 8 == 0 || at + 1 == batches.len() {
            let rows: usize = editions.iter().flatten().map(|edition| edition.sections.rows + edition.rows.len()).sum();
            eprintln!(
                "{} of {} batches, {rows} section rows, {} GB of scratch, {:?}",
                at + 1,
                batches.len(),
                used(&arguments.scratch) >> 30,
                start.elapsed()
            );
        }
    }
    try_for_each_mut(pool, &mut editions, |edition| {
        let Some(edition) = edition else { return Ok(()) };
        edition.seen = HashSet::new();
        if !edition.rows.is_empty() {
            edition.write_shard(&sections("train"))?;
        }
        if !edition.tests.is_empty() {
            let tests: Vec<_> = edition.tests.iter().collect();
            edition.held_out = write_pair_shard(&sections("test"), &edition.name, 0, &tests)?;
        }
        edition.tests = Vec::new();
        Ok(edition.links.flush()?)
    })?;
    eprintln!("sections written, {:?}", start.elapsed());

    let mut tallies = Vec::new();
    let mut names = Vec::new();
    let mut leads: Vec<Option<Leads>> = Vec::new();
    for edition in editions {
        let Some(Edition { name, read, excluded, repeated, sections, held_out, leads: writer, .. }) = edition else {
            names.push(String::new());
            leads.push(None);
            tallies.push(None);
            continue;
        };
        names.push(name);
        leads.push(Some(writer.finish()?));
        tallies.push(Some((read, excluded, repeated, sections, held_out)));
    }
    let places = arrange(&leads, arguments.aligned_rows);
    let mut wanted: Vec<HashSet<u32>> = vec![HashSet::new(); leads.len()];
    places.iter().for_each(|&(wiki, at)| _ = wanted[wiki as usize].insert(at));

    println!(
        "language\tdocuments\texcluded\trepeated\tsection_rows\twith_other_sections\tsection_bytes\tleads\tanchor_rows\twith_other_leads\tanchor_bytes\taligned_rows\ttest_rows\ttest_anchor_rows"
    );
    // A link's words name their article in the edition's own language, and stand for a title in the
    // aligned set.
    let mut named: Vec<HashMap<u32, Box<str>>> = Vec::new();
    let (mut likenesses, mut totals) = (Likenesses::default(), [Written::default(); 4]);
    for ((name, leads), tally) in names.iter().zip(&leads).zip(tallies) {
        let (Some(leads), Some((read, excluded, repeated, section, held_out))) = (leads, tally) else {
            named.push(HashMap::new());
            continue;
        };
        let links = arguments.scratch.join(format!("{name}.links"));
        let (queries, likeness) = queries(&links, leads, arguments.least_links, arguments.title_share, pool)?;
        std::fs::remove_file(links)?;
        for (all, own) in [(&mut likenesses.links, likeness.links), (&mut likenesses.queries, likeness.queries)] {
            all.iter_mut().zip(own).for_each(|(all, own)| *all += own);
        }
        let (tests, queries): (Vec<_>, Vec<_>) =
            queries.into_iter().partition(|query| leads.by_page[query.target as usize].is_held_out);
        let row = |query: &Query| {
            let lead = leads.by_page[query.target as usize];
            PairRow {
                query: query.words.to_string(),
                passage: leads.texts(query.target).1.into(),
                others: query.others.iter().map(|&at| leads.texts(at).1.into()).collect(),
                item: subject(lead.key, lead.item),
                source: subject(lead.key, lead.item),
                document: lead.key,
                detail: query.links,
            }
        };
        let anchor = write_pair_shards(&anchors("train"), name, &queries, row, pool)?;
        let test_anchor = write_pair_shards(&anchors("test"), name, &tests, row, pool)?;
        let wanted = &wanted[named.len()];
        let words =
            queries.into_iter().filter(|query| query.likeness != Likeness::Same && wanted.contains(&query.target));
        named.push(words.map(|query| (query.target, query.words)).collect());
        println!(
            "{name}\t{read}\t{excluded}\t{repeated}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}",
            section.rows,
            section.others,
            section.bytes,
            leads.by_page.len(),
            anchor.rows,
            anchor.others,
            anchor.bytes,
            wanted.len(),
            held_out.rows,
            test_anchor.rows
        );
        for (total, own) in totals.iter_mut().zip([section, anchor, held_out, test_anchor]) {
            *total += own;
        }
    }
    eprintln!("anchors written, {:?}", start.elapsed());
    eprintln!(
        "links by likeness to the title, same, part, other: {:?}; distinct words: {:?}",
        likenesses.links, likenesses.queries
    );

    let row = |&(wiki, at): &Place| {
        let leads = leads[wiki as usize].as_ref().expect("an edition with leads");
        let (title, text) = leads.texts(at);
        let lead = leads.by_page[at as usize];
        // Half the subjects that links name keep their title.
        let words = named[wiki as usize].get(&at).filter(|_| sz::hash(lead.key.to_le_bytes()).is_multiple_of(2));
        PairRow {
            query: words.map_or(title, |words| words).into(),
            passage: text.into(),
            others: Vec::new(),
            item: subject(lead.key, lead.item),
            source: subject(lead.key, lead.item),
            document: lead.key,
            detail: u32::from(words.is_some()),
        }
    };
    let aligned = write_pair_shards(&set("wikipedia-aligned", "train", None, "is_link"), "mixed", &places, row, pool)?;
    drop(leads);
    std::fs::remove_dir_all(&arguments.scratch)?;
    for (name, written) in
        ["sections", "anchors", "sections test", "anchors test"].iter().zip(totals).chain([(&"aligned", aligned)])
    {
        eprintln!(
            "{name}: {} rows, {} with negatives, {} shards, {} bytes on disk",
            written.rows, written.others, written.shards, written.bytes
        );
    }
    eprintln!("done, {:?}", start.elapsed());
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pool(threads: usize) -> fu::ThreadPool {
        crate::library::worker_pools_and_footprint::spawn(std::num::NonZeroUsize::new(threads)).unwrap()
    }

    const FLOORS: Floors = Floors { section: 20, article: 20 };

    fn section(level: u8, heading: &'static str, text: &'static str) -> Section<'static> {
        Section { heading, level, text }
    }

    #[test]
    fn prose_leaves_out_tables_footnotes_and_lists() {
        let mixed = section(
            2,
            "History",
            "## History\nThe mill was built in 1820.[3][note 1]\n| a | b |\n1. ↑ Smith 1990\n- one\n",
        );
        assert_eq!(prose(mixed, FLOORS).as_deref(), Some("The mill was built in 1820.\n- one"));
        assert_eq!(
            prose(section(2, "Films", "## Films\nHis films are:\n- The first film\n- The second film\n"), FLOORS),
            None
        );
    }

    #[test]
    fn a_long_passage_ends_with_a_sentence() {
        let sentence = "これは長い記事の一文である。";
        let passage = sentence.repeat(200);
        let kept = cut(&passage);
        assert!(kept.len() <= PASSAGE_BYTES && kept.len() + sentence.len() > PASSAGE_BYTES);
        assert!(kept.ends_with('。'));
    }

    #[test]
    fn other_sections_are_never_the_lead_a_neighbour_or_a_relative() {
        let sections = [
            section(0, "", "lead"),
            section(2, "Life", "life"),
            section(3, "Youth", "youth"),
            section(3, "Age", "age"),
            section(2, "Work", "work"),
            section(2, "Death", "death"),
        ];
        let proses: Vec<_> = sections.iter().map(|section| Some(section.text.to_string())).collect();
        for seed in 0..64 {
            for row in section_rows("Ada", &sections, &proses, seed) {
                let others: Vec<_> = row.other_sections.iter().map(String::as_str).collect();
                assert!(!others.contains(&"lead"));
                match row.query.as_str() {
                    "Ada" => assert!(others.is_empty()),
                    "Ada: Life" => assert!(others.iter().all(|other| ["work", "death"].contains(other))),
                    "Ada: Life: Age" => assert_eq!(others, ["death"]),
                    _ => {}
                }
            }
        }
    }

    #[test]
    fn a_subject_in_many_languages_is_split_into_even_groups() {
        let folder = std::env::temp_dir().join(format!("pack-wikipedia-align-{}", std::process::id()));
        std::fs::create_dir_all(&folder).unwrap();
        let edition = |wiki: u128| {
            let mut writer = LeadWriter::new(&folder.join(wiki.to_string())).unwrap();
            for page in 0..20_u128 {
                let covers = page != 7 || wiki < 9;
                writer
                    .push(wiki << 112 | page << 80, if covers { page as u32 + 1 } else { 0 }, false, "title", "text")
                    .unwrap();
            }
            Some(writer.finish().unwrap())
        };
        let editions: Vec<_> = (0..10).map(edition).collect();
        let places = arrange(&editions, usize::MAX);
        std::fs::remove_dir_all(&folder).unwrap();
        assert_eq!(places.len(), 199);
        let groups: Vec<_> = places.chunk_by(|a, b| a.1 == b.1).collect();
        assert!(groups.iter().all(|group| (4..=8).contains(&group.len())), "subjects take turns");
        assert_eq!(groups.iter().filter(|group| group[0].1 == 7).map(|group| group.len()).sum::<usize>(), 9);
    }

    #[test]
    fn queries_follow_most_links_and_repel_the_other_articles() {
        let folder = std::env::temp_dir().join(format!("pack-wikipedia-links-{}", std::process::id()));
        std::fs::create_dir_all(&folder).unwrap();
        let mut writer = LeadWriter::new(&folder.join("leads")).unwrap();
        let titles = ["Mercury (planet)", "Mercury (element)", "Venus"];
        for (page, title) in titles.iter().enumerate() {
            writer.push((page as u128 + 1) << 80, 0, false, title, "text").unwrap();
        }
        let leads = writer.finish().unwrap();
        let mut spilled = Vec::new();
        let links = [
            (1, "Mercury"),
            (1, "Mercury"),
            (1, "Mercury"),
            (2, "Mercury"),
            (3, "Venus"),
            (3, "Venus"),
            (3, "morning star"),
        ];
        for (page, words) in links {
            spilled.extend(u32::to_le_bytes(page));
            spilled.push(words.len() as u8);
            spilled.extend(words.as_bytes());
        }
        std::fs::write(folder.join("links"), spilled).unwrap();
        let (mut queries, _) = queries(&folder.join("links"), &leads, 1, 0.5, &mut pool(2)).unwrap();
        std::fs::remove_dir_all(&folder).unwrap();
        queries.sort_by(|a, b| a.words.cmp(&b.words));
        let found: Vec<_> = queries.iter().map(|query| (&*query.words, query.target, query.others.clone())).collect();
        assert_eq!(found, [("Mercury", 0, vec![1]), ("morning star", 2, vec![])]);
    }

    #[test]
    fn a_section_is_named_beside_its_subject() {
        let document = 0x004a000cdcde804dad3c4ac000000000;
        assert_eq!(section_key(document, 1), 0x004a000cdcde804dad3c4ac000400000);
        assert_eq!(subject(document, 0x124fa6), 0xffff00124fa680008000000000000000);
        assert_eq!(subject(document, 0), document);
    }
}
