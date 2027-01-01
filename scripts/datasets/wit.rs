//! Wikipedia Image Text: pictures of Wikipedia articles with the caption that each edition gives.
//!
//! Training holds the rows of `wit_base` that have an attribution text. The held-out test takes its
//! photographs from the other rows, and from the test and validation files of the first release.
//! Those give addresses alone, so their pictures come from `mteb/wit`, a copy of a part of them,
//! and are found there by their captions. The test is made in two sets, with the check of
//! `check_shards_against_tests pictures` between them:
//!
//! - `wit-candidates` packs more photographs than the test needs into `wit-candidates/test`, none
//!   under the file name of a trained picture;
//! - `wit-multilingual` reads that folder among the downloads. It leaves out what the lists of the
//!   check in `matches` name, and one of every two candidates that `matches/wit-candidates.tsv`
//!   finds alike. It writes one shared gallery as `frozen` and the captions of each language
//!   beside it. `in-training-text.tsv` in that folder names, by key and language, the captions
//!   that a training text holds, which are marked and kept.
//!
//! File: scripts/datasets/wit.rs
//! Author: Ash Vardanian
//! Date: December 30, 2026

use std::cmp::Reverse;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use anyhow::{Context, Result, ensure};
use arrow::array::{
    Array, ArrayRef, AsArray, BooleanArray, FixedSizeBinaryArray, Float64Array, Int32Array, Int64Array, ListArray,
    ListBuilder, RecordBatch, StringArray, StringBuilder, StructArray,
};
use arrow::buffer::OffsetBuffer;
use arrow::datatypes::{DataType, Field, Int32Type, Int64Type};
use flate2::read::MultiGzDecoder;
use forkunion as fu;
use parquet::arrow::ProjectionMask;
use parquet::arrow::arrow_reader::{ParquetRecordBatchReaderBuilder, RowSelection};
use stringzilla as sz;
use turbojpeg::{Colorspace, DecompressHeader, Decompressor};

use crate::library::downloads_and_row_readers::{
    Dataset, Folders, Reader, Set, Source, batches, csv_column, file_name, file_stem, glob_paths,
};
use crate::library::parquet_and_tar_shards::{self, TAR_BLOCK, write_hex};
use crate::library::row_keys_and_fingerprints::{sha256_many, uuid};
use crate::library::text_columns_and_folding::decode_nested_html_entities_into;
use crate::library::worker_pools_and_footprint::{map_in_order, try_for_each};

pub const DATASET: Dataset = Dataset {
    name: "wit",
    sources: &[
        Source::Hub {
            repository: "wikimedia/wit_base",
            revision: "ff6d4fb32fd566d3a1fa20e946cba3234179465e",
            patterns: &["data/*.parquet"],
        },
        Source::Hub {
            repository: "mteb/wit",
            revision: "a2bcf2c2e6c0b59cd778ffed0d6c1f64f620bc8f",
            patterns: &["data/*.parquet"],
        },
        official("https://storage.googleapis.com/gresearch/wit/wit_v1.test.all-00000-of-00005.tsv.gz"),
        official("https://storage.googleapis.com/gresearch/wit/wit_v1.test.all-00001-of-00005.tsv.gz"),
        official("https://storage.googleapis.com/gresearch/wit/wit_v1.test.all-00002-of-00005.tsv.gz"),
        official("https://storage.googleapis.com/gresearch/wit/wit_v1.test.all-00003-of-00005.tsv.gz"),
        official("https://storage.googleapis.com/gresearch/wit/wit_v1.test.all-00004-of-00005.tsv.gz"),
        official("https://storage.googleapis.com/gresearch/wit/wit_v1.val.all-00000-of-00005.tsv.gz"),
        official("https://storage.googleapis.com/gresearch/wit/wit_v1.val.all-00001-of-00005.tsv.gz"),
        official("https://storage.googleapis.com/gresearch/wit/wit_v1.val.all-00002-of-00005.tsv.gz"),
        official("https://storage.googleapis.com/gresearch/wit/wit_v1.val.all-00003-of-00005.tsv.gz"),
        official("https://storage.googleapis.com/gresearch/wit/wit_v1.val.all-00004-of-00005.tsv.gz"),
    ],
    sets: &[
        Set { name: "wit-candidates", folder: "wit-candidates", reader: Reader::Shards(write_candidates) },
        Set { name: "wit-multilingual", folder: "wit", reader: Reader::Shards(write_test) },
    ],
};

const fn official(address: &'static str) -> Source {
    Source::Address { address, folder: "wit-official", size: None, sha256: None }
}

/// Captions wanted of each language, and those packed before the check takes some out.
const WANTED: usize = 1_500;
const CANDIDATES_WANTED: usize = 2_500;
const PICTURES_IN_SHARD: usize = 5_000;
const FROZEN_IN_SHARD: usize = 1_000;

/// The first and the last letter of each of its ranges.
type Script = &'static [[char; 2]];
const ARABIC: Script =
    &[['\u{600}', '\u{6ff}'], ['\u{750}', '\u{77f}'], ['\u{fb50}', '\u{fdff}'], ['\u{fe70}', '\u{feff}']];
const CYRILLIC: Script = &[['\u{400}', '\u{52f}']];

/// The languages as WIT and as BCP 47 name them, with the letters of their captions if those are
/// not Latin.
const LANGUAGES: [(&str, &str, Script); 26] = [
    ("ar", "ar", ARABIC),
    ("az", "az", &[]),
    ("bg", "bg", CYRILLIC),
    ("bn", "bn", &[['\u{980}', '\u{9ff}']]),
    ("ca", "ca", &[]),
    ("el", "el", &[['\u{370}', '\u{3ff}'], ['\u{1f00}', '\u{1fff}']]),
    ("en", "en", &[]),
    ("eu", "eu", &[]),
    ("fa", "fa", ARABIC),
    ("hi", "hi", &[['\u{900}', '\u{97f}']]),
    ("hy", "hy", &[['\u{530}', '\u{58f}'], ['\u{fb13}', '\u{fb17}']]),
    ("iw", "he", &[['\u{590}', '\u{5ff}']]),
    ("ka", "ka", &[['\u{10a0}', '\u{10ff}'], ['\u{1c90}', '\u{1cbf}']]),
    ("kk", "kk", CYRILLIC),
    ("kn", "kn", &[['\u{c80}', '\u{cff}']]),
    (
        "ko",
        "ko",
        &[['\u{1100}', '\u{11ff}'], ['\u{3130}', '\u{318f}'], ['\u{4e00}', '\u{9fff}'], ['\u{ac00}', '\u{d7af}']],
    ),
    ("ml", "ml", &[['\u{d00}', '\u{d7f}']]),
    ("my", "my", &[['\u{1000}', '\u{109f}']]),
    ("ru", "ru", CYRILLIC),
    // Written in both of its scripts.
    ("sr", "sr", &[]),
    ("ta", "ta", &[['\u{b80}', '\u{bff}']]),
    ("te", "te", &[['\u{c00}', '\u{c7f}']]),
    ("th", "th", &[['\u{e00}', '\u{e7f}']]),
    ("tr", "tr", &[]),
    ("ur", "ur", ARABIC),
    ("zh", "zh", &[['\u{3400}', '\u{4dbf}'], ['\u{4e00}', '\u{9fff}']]),
];

/// The name of the file that an address ends in, escaped or not.
pub fn file_of(address: &str) -> String {
    let (mut rest, mut name) = (address.rsplit('/').next().unwrap_or(address).as_bytes(), Vec::new());
    while let [first, after @ ..] = rest {
        let escaped = after.get(..2).filter(|_| *first == b'%').and_then(|digits| str::from_utf8(digits).ok());
        let escaped = escaped.and_then(|digits| u8::from_str_radix(digits, 16).ok());
        name.push(escaped.unwrap_or(if *first == b' ' { b'_' } else { *first }));
        rest = if escaped.is_some() { &after[2..] } else { after };
    }
    String::from_utf8_lossy(&name).into_owned()
}

/// The letters and digits of a text in lowercase, which are all that comparisons look at.
fn fold(text: &str) -> String {
    text.chars().filter(|letter| letter.is_alphanumeric()).flat_map(char::to_lowercase).collect()
}

/// Whether a caption says something of the picture that its page's title and its file do not, in
/// the letters of its language.
fn is_usable(tag: &str, script: Script, caption: &str, title: &str, file: &str) -> bool {
    let (letters, words) = (caption.chars().filter(|letter| letter.is_alphabetic()), caption.split_whitespace());
    let count = letters.clone().count();
    let own = letters.filter(|letter| script.iter().any(|[first, last]| (first..=last).contains(&letter))).count();
    // Languages written without spaces are judged by their letters alone
    let is_long_enough = match tag.split('-').next() {
        Some("ko" | "zh" | "ja" | "yue" | "wuu" | "gan") => count >= 8,
        Some("my" | "th" | "km" | "lo" | "bo") => count >= 12,
        _ => count >= 12 && words.count() >= 3,
    };
    let folded = fold(caption);
    let stem = file.rsplit_once('.').map_or(file, |(stem, _)| stem);
    caption.len() < 1000
        && is_long_enough
        && (script.is_empty() || own * 10 >= count * 7)
        && folded != fold(title)
        && folded != fold(stem)
}

/// A language as `LANGUAGES` renames it, with its letters; WIT's own name and no letters where it
/// does not.
fn tag_and_script(wit: &str) -> (&str, Script) {
    let renamed = LANGUAGES.iter().find(|(name, ..)| *name == wit);
    renamed.map_or((wit, &[]), |&(_, tag, script)| (tag, script))
}

/// Buffers that `append_edition_captions` refills from picture to picture.
#[derive(Default)]
pub struct EditionCaptionsScratch {
    decoded: String,
    decoded_once: String,
    accepted_pages: Vec<usize>,
}

/// Appends a picture's row to the two columns: the first usable caption of each language in which
/// Wikipedia's editions describe it, with HTML references read, and that language, which keeps
/// WIT's name unless `LANGUAGES` renames it. A held-out picture gets an empty row, so that no
/// caption of a test reaches training: one of the held-out test itself, of a frozen test, or one
/// that the check of `check_shards_against_tests pictures` finds alike to a test picture.
pub fn append_edition_captions(
    [languages, titles, captions]: [&ArrayRef; 3],
    file: &str,
    is_held_out: bool,
    scratch: &mut EditionCaptionsScratch,
    captions_of_rows: &mut ListBuilder<StringBuilder>,
    languages_of_rows: &mut ListBuilder<StringBuilder>,
) {
    scratch.accepted_pages.clear();
    let pages = if is_held_out { 0 } else { languages.len() };
    for page in 0..pages {
        let (wit, caption) = (text(languages, page), text(captions, page));
        let (tag, script) = tag_and_script(wit);
        let is_repeated =
            scratch.accepted_pages.iter().any(|&accepted| tag_and_script(text(languages, accepted)).0 == tag);
        if wit.is_empty() || caption.is_empty() || is_repeated {
            continue;
        }
        let has_references = decode_nested_html_entities_into(caption, &mut scratch.decoded, &mut scratch.decoded_once);
        let caption = if has_references { scratch.decoded.as_str() } else { caption };
        if is_usable(tag, script, caption, text(titles, page), file) {
            scratch.accepted_pages.push(page);
            captions_of_rows.values().append_value(caption);
            languages_of_rows.values().append_value(tag);
        }
    }
    captions_of_rows.append(true);
    languages_of_rows.append(true);
}

/// A picture that was never trained, with its captions by language.
struct Candidate {
    file: String,
    address: String,
    /// The place among `picture_files` of the file that holds it, and its row there.
    place: Option<(usize, usize)>,
    /// The file of the first release that lists it, `test` or `val`.
    official_split: Option<&'static str>,
    original: [i32; 2],
    captions: BTreeMap<usize, String>,
}

/// What a file of the source gives.
#[derive(Default)]
struct Pages {
    /// Hashes of the file names of the trained pictures.
    trained: Vec<u64>,
    /// Hashes of every caption with its language, and of the file name of its picture.
    captions: Vec<[u64; 2]>,
    /// The hash of every caption of the official files with its language, and the file name.
    official: Vec<(u64, String)>,
    candidates: Vec<Candidate>,
}

impl Pages {
    /// Notes a caption, and gives it to the candidate as its first usable one of the language.
    fn caption(&mut self, candidate: &mut Candidate, wit: &str, title: &str, caption: &str) {
        let Some(language) = LANGUAGES.iter().position(|(name, ..)| *name == wit) else { return };
        self.captions.push([hash_caption(wit, caption), sz::hash(&candidate.file, 0)]);
        if !candidate.captions.contains_key(&language)
            && is_usable(LANGUAGES[language].1, LANGUAGES[language].2, caption, title, &candidate.file)
        {
            candidate.captions.insert(language, caption.to_string());
        }
    }

    /// Keeps the candidate if it is a photograph or scanned art, which these formats hold.
    fn offer(&mut self, candidate: Candidate, format: &str) {
        if !candidate.captions.is_empty() && matches!(format, "image/jpeg" | "image/tiff") {
            self.candidates.push(candidate);
        }
    }
}

fn hash_caption(wit: &str, caption: &str) -> u64 {
    sz::hash(format!("{wit} {}", fold(caption)), 0)
}

fn text(column: &ArrayRef, row: usize) -> &str {
    let column = column.as_string::<i32>();
    if column.is_null(row) { "" } else { column.value(row).trim() }
}

fn column<'batch>(batch: &'batch RecordBatch, name: &str) -> Result<&'batch ArrayRef> {
    batch.column_by_name(name).with_context(|| format!("no column {name}"))
}

/// The columns of `wit_base` that name a picture and say what its pages hold.
const BASE_COLUMNS: [&str; 8] = [
    "image_url",
    "original_width",
    "original_height",
    "mime_type",
    "caption_attribution_description",
    "wit_features.language",
    "wit_features.page_title",
    "wit_features.caption_reference_description",
];

fn read_base(path: &Path, file: usize) -> Result<Pages> {
    let (mut pages, mut first_row) = (Pages::default(), 0);
    for batch in batches(path, &BASE_COLUMNS)? {
        let batch = batch?;
        let [addresses, formats, attributions] =
            ["image_url", "mime_type", "caption_attribution_description"].map(|name| column(&batch, name));
        let (addresses, formats, attributions) = (addresses?, formats?, attributions?);
        let sides = [column(&batch, "original_width")?, column(&batch, "original_height")?];
        let features = column(&batch, "wit_features")?.as_struct();
        let [languages, titles, captions] = ["language", "page_title", "caption_reference_description"]
            .map(|name| features.column_by_name(name).with_context(|| format!("no feature {name}")));
        let (languages, titles, captions) = (languages?, titles?, captions?);
        for row in 0..batch.num_rows() {
            let address = text(addresses, row);
            let mut candidate = Candidate {
                file: file_of(address),
                address: address.to_string(),
                place: Some((file, first_row + row)),
                official_split: None,
                original: sides.map(|side| side.as_primitive::<Int32Type>().value(row)),
                captions: BTreeMap::new(),
            };
            let [languages, titles, captions] =
                [languages, titles, captions].map(|lists| lists.as_list::<i32>().value(row));
            for page in 0..languages.len() {
                let caption = text(&captions, page);
                if !caption.is_empty() {
                    pages.caption(&mut candidate, text(&languages, page), text(&titles, page), caption);
                }
            }
            if text(attributions, row).is_empty() {
                pages.offer(candidate, text(formats, row));
            } else {
                pages.trained.push(sz::hash(&candidate.file, 0));
            }
        }
        first_row += batch.num_rows();
    }
    Ok(pages)
}

fn read_official(path: &Path) -> Result<Pages> {
    let mut pages = Pages::default();
    let is_test = file_name(path)?.starts_with("wit_v1.test");
    let rows = MultiGzDecoder::new(File::open(path)?);
    let mut rows = csv::ReaderBuilder::new().delimiter(b'\t').from_reader(rows);
    let names = ["language", "image_url", "page_title", "caption_reference_description", "mime_type"];
    let [language, address, title, caption, format] = columns_of(rows.headers()?, names)?;
    let [width, height] = columns_of(rows.headers()?, ["original_width", "original_height"])?;
    for row in rows.records() {
        let row = row?;
        let mut candidate = Candidate {
            file: file_of(&row[address]),
            address: row[address].to_string(),
            place: None,
            official_split: Some(if is_test { "test" } else { "val" }),
            original: [row[width].parse().unwrap_or(0), row[height].parse().unwrap_or(0)],
            captions: BTreeMap::new(),
        };
        let caption = row[caption].trim();
        if !caption.is_empty() {
            pages.official.push((hash_caption(&row[language], caption), candidate.file.clone()));
            pages.caption(&mut candidate, &row[language], row[title].trim(), caption);
        }
        pages.offer(candidate, &row[format]);
    }
    Ok(pages)
}

fn columns_of<const COUNT: usize>(headers: &csv::StringRecord, names: [&str; COUNT]) -> Result<[usize; COUNT]> {
    let mut found = [0; COUNT];
    for (found, name) in found.iter_mut().zip(names) {
        *found = csv_column(headers, name)?;
    }
    Ok(found)
}

/// The files that hold pictures: those of `wit_base`, and after them those of `mteb/wit`.
fn picture_files(download: &Path) -> Result<[Vec<PathBuf>; 2]> {
    Ok([glob_paths(download, "data/*.parquet")?, glob_paths(download, "../mteb--wit/data/*.parquet")?])
}

/// The file name of each row of a file of `mteb/wit` whose captions one official picture alone has.
fn name_rows(path: &Path, official: &HashMap<u64, HashSet<String>>) -> Result<Vec<Option<String>>> {
    let language = file_stem(path)?.split('-').next().context("no language")?;
    let mut names = Vec::new();
    for batch in batches(path, &["captions"])? {
        let batch = batch?;
        let captions = column(&batch, "captions")?.as_list::<i32>();
        names.extend((0..batch.num_rows()).map(|row| {
            let captions = captions.value(row);
            let hashes = (0..captions.len()).map(|at| hash_caption(language, text(&captions, at)));
            let found: HashSet<&String> = hashes.filter_map(|hash| official.get(&hash)).flatten().collect();
            found.iter().next().filter(|_| found.len() == 1).map(|name| (*name).clone())
        }));
    }
    Ok(names)
}

/// Every photograph that was never trained under its file name, with the captions that no other
/// picture of WIT shares in their language, and apart from them those under a trained name.
fn read_candidates(download: &Path, pool: &mut fu::ThreadPool) -> Result<[Vec<Candidate>; 2]> {
    let [base, copies] = picture_files(download)?;
    let official = glob_paths(download, "../wit-official/*.tsv.gz")?;
    let read = map_in_order(pool, base.len() + official.len(), |at| match base.get(at) {
        Some(path) => read_base(path, at).with_context(|| path.display().to_string()),
        None => read_official(&official[at - base.len()]),
    })?;
    let (mut trained, mut captions, mut by_file) = (HashSet::new(), Vec::new(), BTreeMap::<String, Candidate>::new());
    let mut named = HashMap::<u64, HashSet<String>>::new();
    for pages in read {
        let pages = pages?;
        trained.extend(pages.trained);
        captions.extend(pages.captions);
        for (caption, file) in pages.official {
            named.entry(caption).or_default().insert(file);
        }
        for candidate in pages.candidates {
            let known = by_file.entry(candidate.file.clone()).or_insert_with(|| Candidate {
                captions: BTreeMap::new(),
                file: candidate.file.clone(),
                address: candidate.address.clone(),
                ..candidate
            });
            known.official_split = known.official_split.or(candidate.official_split);
            for (language, caption) in candidate.captions {
                known.captions.entry(language).or_insert(caption);
            }
        }
    }
    let copies_named = map_in_order(pool, copies.len(), |at| name_rows(&copies[at], &named))?;
    for (at, names) in copies_named.into_iter().enumerate() {
        for (row, name) in names?.into_iter().enumerate() {
            if let Some(candidate) = name.and_then(|name| by_file.get_mut(&name)) {
                candidate.place = candidate.place.or(Some((base.len() + at, row)));
            }
        }
    }
    captions.sort_unstable();
    captions.dedup();
    let repeated: HashSet<u64> =
        captions.windows(2).filter(|pair| pair[0][0] == pair[1][0]).map(|pair| pair[0][0]).collect();
    let mut candidates: Vec<Candidate> = by_file.into_values().collect();
    for candidate in &mut candidates {
        candidate
            .captions
            .retain(|&language, caption| !repeated.contains(&hash_caption(LANGUAGES[language].0, caption)));
    }
    candidates.retain(|candidate| candidate.place.is_some() && !candidate.captions.is_empty());
    let (trained, candidates) =
        candidates.into_iter().partition(|candidate: &Candidate| trained.contains(&sz::hash(&candidate.file, 0)));
    Ok([candidates, trained])
}

/// Chooses pictures until every language has `wanted` captions or no more: the official ones first,
/// and those with captions in the most languages, so that the gallery that all share stays small.
fn choose<Picture>(
    mut pictures: Vec<Picture>,
    wanted: usize,
    candidate: impl Fn(&Picture) -> &Candidate,
) -> Vec<Picture> {
    let mut held = [0; LANGUAGES.len()];
    pictures.sort_by_key(|picture| {
        (candidate(picture).official_split.is_none(), Reverse(candidate(picture).captions.len()))
    });
    pictures.retain(|picture| {
        let is_wanted = candidate(picture).captions.keys().any(|&language| held[language] < wanted);
        candidate(picture).captions.keys().filter(|_| is_wanted).for_each(|&language| held[language] += 1);
        is_wanted
    });
    pictures
}

/// The pictures at some rows of a file of `wit_base`, in the order of the rows.
fn read_rows(path: &Path, rows: &[usize]) -> Result<Vec<Vec<u8>>> {
    let builder = ParquetRecordBatchReaderBuilder::try_new(File::open(path)?)?;
    let mask = ProjectionMask::columns(builder.parquet_schema(), ["image.bytes"]);
    let count = usize::try_from(builder.metadata().file_metadata().num_rows())?;
    let selection = RowSelection::from_consecutive_ranges(rows.iter().map(|&row| row..row + 1), count);
    let mut pictures = Vec::with_capacity(rows.len());
    for batch in builder.with_projection(mask).with_row_selection(selection).with_batch_size(256).build()? {
        let batch = batch?;
        let bytes = column(&batch, "image")?.as_struct().column(0).as_binary::<i32>().clone();
        pictures.extend(bytes.iter().map(|picture| picture.unwrap_or_default().to_vec()));
    }
    ensure!(pictures.len() == rows.len(), "{} holds {} of {} rows", path.display(), pictures.len(), rows.len());
    Ok(pictures)
}

/// Writes the `.tar` of a shard and returns the columns that place its pictures there.
fn write_tar(path: &Path, pictures: &[(&[u8; 32], &[u8])]) -> Result<[ArrayRef; 2]> {
    let mut tar = tar::Builder::new(BufWriter::new(File::create_new(path.with_extension("tar"))?));
    let (mut end, mut offsets) = (0, Vec::with_capacity(pictures.len()));
    for (key, jpeg) in pictures {
        let mut header = tar::Header::new_ustar();
        header.set_size(jpeg.len() as u64);
        header.set_mode(0o644);
        parquet_and_tar_shards::write_name(header.as_mut_bytes(), key, b"jpg")?;
        tar.append(&header, *jpeg)?;
        offsets.push(i64::try_from(end + TAR_BLOCK)?);
        end += TAR_BLOCK + jpeg.len().next_multiple_of(TAR_BLOCK);
    }
    tar.into_inner()?.flush()?;
    let lengths = pictures.iter().map(|(_, jpeg)| i64::try_from(jpeg.len())).collect::<Result<Vec<_>, _>>()?;
    Ok([Arc::new(Int64Array::from(offsets)), Arc::new(Int64Array::from(lengths))])
}

fn write_shard(path: &Path, columns: Vec<(&str, ArrayRef, bool)>) -> Result<()> {
    let batch = RecordBatch::try_from_iter_with_nullable(columns)?;
    let mut writer = parquet_and_tar_shards::writer(File::create_new(path)?, batch.schema(), 1_000)?;
    writer.write(&batch)?;
    writer.close()?;
    Ok(())
}

/// A picture as it is stored, and what the source says of it.
struct Photograph {
    key: [u8; 32],
    jpeg: Vec<u8>,
    stored: [i32; 2],
    candidate: Candidate,
}

fn strings<'a>(photographs: &'a [&Photograph], value: impl Fn(&'a Photograph) -> Option<&'a str>) -> ArrayRef {
    Arc::new(photographs.iter().map(|photograph| value(photograph)).collect::<StringArray>())
}

fn integers(photographs: &[&Photograph], value: impl Fn(&Photograph) -> i32) -> ArrayRef {
    Arc::new(Int32Array::from_iter_values(photographs.iter().map(|photograph| value(photograph))))
}

/// The 32 bytes of each key, and the 16 of the identity made from it.
fn identities(photographs: &[&Photograph]) -> Result<[ArrayRef; 2]> {
    let keys = photographs.iter().map(|photograph| photograph.key);
    let names = photographs.iter().map(|photograph| uuid("file", &[&photograph.key]));
    Ok([Arc::new(FixedSizeBinaryArray::try_from_iter(keys)?), Arc::new(FixedSizeBinaryArray::try_from_iter(names)?)])
}

fn lists<'a, Row: Iterator<Item = &'a str>>(rows: impl Iterator<Item = Row>) -> ArrayRef {
    let mut lists = ListBuilder::new(StringBuilder::new()).with_field(Field::new("element", DataType::Utf8, true));
    rows.for_each(|row| lists.append_value(row.map(Some)));
    Arc::new(lists.finish())
}

/// Whether the check can read the JPEG, and its sides are in the proportion that the source gives.
fn is_fit(header: &DecompressHeader, [width, height]: [i32; 2]) -> bool {
    let (stored, original) = (header.width as f64 / header.height as f64, f64::from(width) / f64::from(height));
    !matches!(header.colorspace, Colorspace::CMYK | Colorspace::YCCK) && (stored / original).ln().abs() < 0.05
}

fn write_candidates(folders: &Folders, pool: &mut fu::ThreadPool) -> Result<(usize, usize)> {
    let [candidates, trained] = read_candidates(folders.download, pool)?;
    let read = candidates.len();
    let chosen = choose(candidates, CANDIDATES_WANTED, |candidate| candidate);

    let mut rows = BTreeMap::<usize, Vec<(usize, usize)>>::new();
    for (at, candidate) in chosen.iter().enumerate() {
        if let Some((file, row)) = candidate.place {
            rows.entry(file).or_default().push((row, at));
        }
    }
    let mut rows: Vec<(usize, Vec<(usize, usize)>)> = rows.into_iter().collect();
    rows.iter_mut().for_each(|(_, rows)| rows.sort_unstable());
    let files = picture_files(folders.download)?.concat();
    let read_pictures = map_in_order(pool, rows.len(), |at| {
        let (file, rows) = &rows[at];
        read_rows(&files[*file], &rows.iter().map(|&(row, _)| row).collect::<Vec<_>>())
    })?;
    let mut jpegs = vec![Vec::new(); chosen.len()];
    for ((_, rows), pictures) in rows.iter().zip(read_pictures) {
        rows.iter().zip(pictures?).for_each(|(&(_, at), jpeg)| jpegs[at] = jpeg);
    }

    let mut keys = Vec::with_capacity(jpegs.len());
    sha256_many(&jpegs.iter().map(Vec::as_slice).collect::<Vec<_>>(), &mut keys)?;
    let headers = map_in_order(pool, jpegs.len(), |at| Decompressor::new()?.read_header(&jpegs[at]))?;
    let (mut photographs, mut seen, mut unfit) = (Vec::with_capacity(jpegs.len()), HashSet::new(), 0);
    for (((candidate, jpeg), key), header) in chosen.into_iter().zip(jpegs).zip(keys).zip(headers) {
        let header = header.ok().filter(|header| is_fit(header, candidate.original));
        let Some(header) = header.filter(|_| seen.insert(key)) else {
            unfit += 1;
            continue;
        };
        let stored = [i32::try_from(header.width)?, i32::try_from(header.height)?];
        photographs.push(Photograph { key, jpeg, stored, candidate });
    }
    println!(
        "{unfit} pictures repeat one, have other sides than their source says, or are no JPEG that the check reads"
    );

    let folder = folders.output.join("wit-candidates/test");
    fs::create_dir_all(&folder)?;
    let mut left_out = LeftOut::create(&folder.with_file_name("left-out.tsv"))?;
    trained.iter().try_for_each(|candidate| left_out.add(candidate, "", "the file name of a trained picture"))?;
    left_out.0.flush()?;
    let shards: Vec<&[Photograph]> = photographs.chunks(PICTURES_IN_SHARD).collect();
    try_for_each(pool, shards.len(), |shard| {
        let path = folder.join(format!("all-{shard:05}.parquet"));
        let rows: Vec<&Photograph> = shards[shard].iter().collect();
        let jpegs: Vec<_> = rows.iter().map(|photograph| (&photograph.key, photograph.jpeg.as_slice())).collect();
        let [offsets, lengths] = write_tar(&path, &jpegs)?;
        let [keys, names] = identities(&rows)?;
        write_shard(
            &path,
            vec![
                ("key", keys, false),
                ("tar_byte_offset", offsets, false),
                ("tar_byte_length", lengths, false),
                ("file", strings(&rows, |row| Some(&row.candidate.file)), false),
                ("image_url", strings(&rows, |row| Some(&row.candidate.address)), false),
                ("official_split", strings(&rows, |row| row.candidate.official_split), true),
                ("original_width", integers(&rows, |row| row.candidate.original[0]), false),
                ("original_height", integers(&rows, |row| row.candidate.original[1]), false),
                ("stored_width", integers(&rows, |row| row.stored[0]), false),
                ("stored_height", integers(&rows, |row| row.stored[1]), false),
                (
                    "languages",
                    lists(rows.iter().map(|row| row.candidate.captions.keys().map(|&at| LANGUAGES[at].1))),
                    false,
                ),
                ("captions", lists(rows.iter().map(|row| row.candidate.captions.values().map(String::as_str))), false),
                ("item", names.clone(), false),
                ("source", names, false),
            ],
        )
    })?;
    Ok((read, photographs.len()))
}

/// The list of pictures that a set leaves out, and why.
struct LeftOut(BufWriter<File>);

impl LeftOut {
    fn create(path: &Path) -> Result<Self> {
        let mut list = BufWriter::new(File::create(path)?);
        writeln!(list, "image_url\tofficial_split\tlanguages\tkey\twhy")?;
        Ok(Self(list))
    }

    fn add(&mut self, candidate: &Candidate, key: &str, why: &str) -> Result<()> {
        let languages: Vec<&str> = candidate.captions.keys().map(|&at| LANGUAGES[at].1).collect();
        let (address, split) = (&candidate.address, candidate.official_split.unwrap_or("-"));
        Ok(writeln!(self.0, "{address}\t{split}\t{}\t{key}\t{why}", languages.join(","))?)
    }
}

fn hexadecimal(key: &[u8; 32]) -> String {
    let mut digits = [0; 64];
    write_hex(key, &mut digits);
    String::from_utf8_lossy(&digits).into_owned()
}

/// The photographs that `write_candidates` packed, in its order.
fn read_photographs(folder: &Path) -> Result<Vec<Photograph>> {
    let mut photographs = Vec::new();
    for path in glob_paths(folder, "test/*.parquet")? {
        let tar = fs::read(path.with_extension("tar"))?;
        for batch in batches(&path, &[])? {
            let batch = batch?;
            let integer = |name| Ok::<_, anyhow::Error>(column(&batch, name)?.as_primitive::<Int32Type>().clone());
            let place = |name| Ok::<_, anyhow::Error>(column(&batch, name)?.as_primitive::<Int64Type>().clone());
            let (offsets, lengths) = (place("tar_byte_offset")?, place("tar_byte_length")?);
            let [keys, files, addresses, splits, languages, captions] =
                ["key", "file", "image_url", "official_split", "languages", "captions"]
                    .map(|name| column(&batch, name));
            let (keys, files, addresses) = (keys?.as_fixed_size_binary(), files?, addresses?);
            let (splits, languages, captions) = (splits?, languages?.as_list::<i32>(), captions?.as_list::<i32>());
            let original = [integer("original_width")?, integer("original_height")?];
            let stored = [integer("stored_width")?, integer("stored_height")?];
            for row in 0..batch.num_rows() {
                let start = usize::try_from(offsets.value(row))?;
                let (languages, captions) = (languages.value(row), captions.value(row));
                let captions = (0..languages.len()).map(|at| {
                    let language = LANGUAGES.iter().position(|(_, tag, _)| *tag == text(&languages, at));
                    Ok((language.context("an unknown language")?, text(&captions, at).to_string()))
                });
                photographs.push(Photograph {
                    key: keys.value(row).try_into()?,
                    jpeg: tar[start..start + usize::try_from(lengths.value(row))?].to_vec(),
                    stored: stored.each_ref().map(|side| side.value(row)),
                    candidate: Candidate {
                        file: text(files, row).to_string(),
                        address: text(addresses, row).to_string(),
                        place: None,
                        official_split: ["test", "val"].into_iter().find(|split| *split == text(splits, row)),
                        original: original.each_ref().map(|side| side.value(row)),
                        captions: captions.collect::<Result<_>>()?,
                    },
                });
            }
        }
    }
    Ok(photographs)
}

/// For the key of each candidate, what the check found it alike to: its dataset and its key.
fn read_matches(folder: &Path) -> Result<HashMap<String, Vec<[String; 2]>>> {
    let mut matches = HashMap::<String, Vec<[String; 2]>>::new();
    for path in glob_paths(folder, "matches/*.tsv")? {
        let mut rows = csv::ReaderBuilder::new().delimiter(b'\t').from_path(&path)?;
        let [dataset, key, test_key] = columns_of(rows.headers()?, ["dataset", "key", "test_key"])?;
        for row in rows.records() {
            let row = row?;
            matches.entry(row[test_key].to_string()).or_default().push([&row[dataset], &row[key]].map(str::to_string));
        }
    }
    Ok(matches)
}

/// The queries of `frozen`: the captions of each picture, as the scorer reads them.
fn queries(photographs: &[&Photograph]) -> ArrayRef {
    let captions = || photographs.iter().flat_map(|row| &row.candidate.captions);
    let languages: StringArray = captions().map(|(&at, _)| Some(LANGUAGES[at].1)).collect();
    let texts: StringArray = captions().map(|(_, caption)| Some(caption)).collect();
    let same = |value: &'static str| Arc::new(captions().map(|_| Some(value)).collect::<StringArray>()) as ArrayRef;
    let field = |name: &str| Arc::new(Field::new(name, DataType::Utf8, true));
    let queries = StructArray::from(vec![
        (field("language"), Arc::new(languages) as ArrayRef),
        (field("style"), same("original")),
        (field("writer"), same("human")),
        (field("text"), Arc::new(texts) as ArrayRef),
    ]);
    let lengths = photographs.iter().map(|row| row.candidate.captions.len());
    list_of(queries, OffsetBuffer::from_lengths(lengths))
}

fn list_of(queries: StructArray, offsets: OffsetBuffer<i32>) -> ArrayRef {
    let field = Field::new("element", queries.data_type().clone(), true);
    Arc::new(ListArray::new(Arc::new(field), offsets, Arc::new(queries), None))
}

fn write_test(folders: &Folders, pool: &mut fu::ThreadPool) -> Result<(usize, usize)> {
    let packed = folders.download.join("../wit-candidates");
    let (photographs, matches) = (read_photographs(&packed)?, read_matches(&packed)?);
    let mut in_training_text = HashSet::new();
    let mut rows = csv::ReaderBuilder::new().delimiter(b'\t').from_path(packed.join("in-training-text.tsv"))?;
    let columns = columns_of(rows.headers()?, ["key", "language"])?;
    for row in rows.records() {
        let row = row?;
        in_training_text.insert(columns.map(|column| row[column].to_string()));
    }

    let folder = folders.output.join("wit-multilingual/v4/test");
    fs::create_dir_all(&folder)?;
    let mut left_out = LeftOut::create(&packed.join("left-out-by-look.tsv"))?;
    let (read, mut kept, mut kept_keys) = (photographs.len(), Vec::new(), HashSet::new());
    for photograph in photographs {
        let key = hexadecimal(&photograph.key);
        let is_reason = |[dataset, found]: &&[String; 2]| dataset != "wit-candidates" || kept_keys.contains(found);
        if let Some([dataset, found]) = matches.get(&key).and_then(|found| found.iter().find(is_reason)) {
            left_out.add(&photograph.candidate, &key, &format!("looks like {dataset} {found}"))?;
        } else {
            kept_keys.insert(key);
            kept.push(photograph);
        }
    }
    left_out.0.flush()?;
    let mut gallery = choose(kept, WANTED, |photograph| &photograph.candidate);
    gallery.sort_unstable_by_key(|photograph| photograph.key);

    // Every shard: its subset, the language if it holds one, its number, and its pictures.
    let mut shards = Vec::new();
    let all: Vec<&Photograph> = gallery.iter().collect();
    shards.extend(all.chunks(FROZEN_IN_SHARD).enumerate().map(|(shard, rows)| (None, shard, rows.to_vec())));
    for (language, (_, tag, _)) in LANGUAGES.iter().enumerate() {
        let rows: Vec<&Photograph> =
            gallery.iter().filter(|photograph| photograph.candidate.captions.contains_key(&language)).collect();
        println!("{tag}: {} pictures", rows.len());
        let chunks = rows.chunks(PICTURES_IN_SHARD).enumerate();
        shards.extend(chunks.map(|(shard, rows)| (Some(language), shard, rows.to_vec())));
    }
    try_for_each(pool, shards.len(), |at| {
        let (language, shard, rows) = &shards[at];
        let subset = language.map_or("frozen", |language| LANGUAGES[language].1);
        write_test_shard(&folder.join(format!("{subset}-{shard:05}.parquet")), *language, rows, &in_training_text)
    })?;
    Ok((read, gallery.len()))
}

/// Writes one shard of the gallery, or of the pictures with a caption in one language.
fn write_test_shard(
    path: &Path,
    language: Option<usize>,
    rows: &[&Photograph],
    in_training_text: &HashSet<[String; 2]>,
) -> Result<()> {
    let jpegs: Vec<_> = rows.iter().map(|row| (&row.key, row.jpeg.as_slice())).collect();
    let [offsets, lengths] = write_tar(path, &jpegs)?;
    let [keys, names] = identities(rows)?;
    let same = |value| strings(rows, move |_| Some(value));
    let is_in_training_text =
        |row: &Photograph, at: usize| in_training_text.contains(&[hexadecimal(&row.key), LANGUAGES[at].1.to_string()]);
    let official_split = ("official_split", strings(rows, |row| row.candidate.official_split), true);
    let mut columns =
        vec![("key", keys, false), ("tar_byte_offset", offsets, false), ("tar_byte_length", lengths, false)];
    let Some(language) = language else {
        let queries = queries(rows);
        let none = queries.as_list::<i32>().values().as_struct().slice(0, 0);
        let marked = rows.iter().map(|row| {
            let captions = row.candidate.captions.keys().copied();
            captions.filter(|&at| is_in_training_text(row, at)).map(|at| LANGUAGES[at].1)
        });
        columns.extend([
            ("modality", same("image"), false),
            ("seconds", Arc::new(Float64Array::new_null(rows.len())) as ArrayRef, true),
            ("texts", queries, false),
            ("negatives", list_of(none, OffsetBuffer::new_zeroed(rows.len())), false),
            ("labels", lists(rows.iter().map(|_| std::iter::empty())), false),
            ("languages_in_training_text", lists(marked), false),
            official_split,
            ("source", names, false),
        ]);
        return write_shard(path, columns);
    };
    let marks = rows.iter().map(|row| Some(is_in_training_text(row, language)));
    columns.extend([
        ("dataset", same("wit"), false),
        ("split", same("test"), false),
        ("domain", same("general"), false),
        ("primary_language", same(LANGUAGES[language].1), false),
        ("license", same("cc-by-sa-4.0"), false),
        ("original_width", integers(rows, |row| row.candidate.original[0]), false),
        ("original_height", integers(rows, |row| row.candidate.original[1]), false),
        ("stored_width", integers(rows, |row| row.stored[0]), false),
        ("stored_height", integers(rows, |row| row.stored[1]), false),
        ("caption", strings(rows, |row| Some(&row.candidate.captions[&language])), false),
        ("caption_in_training_text", Arc::new(BooleanArray::from_iter(marks)), false),
        ("image_url", strings(rows, |row| Some(&row.candidate.address)), false),
        official_split,
        ("item", names.clone(), false),
        ("source", names, false),
    ]);
    write_shard(path, columns)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn language(tag: &str) -> usize {
        LANGUAGES.iter().position(|(_, name, _)| *name == tag).unwrap()
    }

    fn candidate(address: &str, languages: &[&str]) -> Candidate {
        Candidate {
            file: file_of(address),
            address: address.into(),
            place: None,
            official_split: None,
            original: [800, 600],
            captions: languages.iter().map(|tag| (language(tag), String::new())).collect(),
        }
    }

    #[test]
    fn one_file_has_one_name_however_its_address_is_escaped() {
        let escaped = "http://upload.wikimedia.org/wikipedia/commons/1/17/Caf%C3%A9_%28Paris%29.jpg";
        assert_eq!(file_of(escaped), file_of("https://upload.wikimedia.org/wikipedia/commons/1/17/Café_(Paris).jpg"));
    }

    #[test]
    fn a_caption_in_other_letters_or_equal_to_the_title_is_no_question() {
        let ((armenian, letters), caption) = (tag_and_script("hy"), "Հին եկեղեցի լեռան ստորոտին");
        assert!(is_usable(armenian, letters, caption, "Եկեղեցի", "Church.jpg"));
        assert!(!is_usable(armenian, letters, caption, "Հին եկեղեցի, լեռան ստորոտին", "Church.jpg"));
        assert!(!is_usable(armenian, letters, "Old church below the mountain", "Եկեղեցի", "Church.jpg"));
        assert!(!is_usable("en", &[], "Old church below the hill", "Church", "Old_church_below_the_hill.jpg"));
    }

    #[test]
    fn a_picture_keeps_the_first_usable_caption_of_each_edition_and_a_test_picture_none() {
        let texts = |texts: &[&str]| -> ArrayRef { Arc::new(StringArray::from(texts.to_vec())) };
        let languages = texts(&["hy", "iw", "he", "zh-TW", "", "ja", "en"]);
        let titles = texts(&["Եկեղեցի", "כנסייה", "כנסייה", "教堂", "Church", "教会", "Church"]);
        let captions = texts(&[
            "Հին եկեղեցի լեռան ստորոտին",
            "כנסייה ישנה למרגלות ההר &amp;quot;הלבן&amp;quot;",
            "כנסייה אחרת ליד הנהר הגדול",
            "山腳下的一座古老教堂",
            "A church without a language",
            "山のふもとの古い教会です",
            "Church",
        ]);
        let mut scratch = EditionCaptionsScratch::default();
        let mut columns = [ListBuilder::new(StringBuilder::new()), ListBuilder::new(StringBuilder::new())];
        let [captions_of_rows, languages_of_rows] = &mut columns;
        for is_held_out in [false, true] {
            let pages = [&languages, &titles, &captions];
            append_edition_captions(
                pages,
                "Church.jpg",
                is_held_out,
                &mut scratch,
                captions_of_rows,
                languages_of_rows,
            );
        }
        let [kept_captions, kept_languages] = columns.map(|mut column| column.finish());
        let row = |lists: &ListArray, row: usize| {
            lists.value(row).as_string::<i32>().iter().map(|text| text.unwrap().to_string()).collect::<Vec<_>>()
        };
        assert_eq!(row(&kept_languages, 0), ["hy", "he", "zh-TW", "ja"]);
        assert_eq!(row(&kept_captions, 0)[1], "כנסייה ישנה למרגלות ההר \"הלבן\"");
        assert!(row(&kept_languages, 1).is_empty() && row(&kept_captions, 1).is_empty());
    }

    #[test]
    fn a_picture_with_captions_in_more_languages_is_chosen_before_two_of_one() {
        let pictures = vec![candidate("a", &["hy"]), candidate("b", &["ka"]), candidate("c", &["hy", "ka"])];
        let chosen = choose(pictures, 1, |candidate| candidate);
        assert_eq!(chosen.iter().map(|candidate| candidate.file.as_str()).collect::<Vec<_>>(), ["c"]);
    }
}
