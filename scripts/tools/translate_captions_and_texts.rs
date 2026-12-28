//! Picks the English captions and the languages of listed rows, and writes them as tables of
//! requests for the translator, in the order in which training needs the rows.
//!
//! File: scripts/tools/translate_captions_and_texts.rs
//! Author: Ash Vardanian
//! Date: December 27, 2026

mod request_translations_text;

use std::collections::{BTreeMap, HashMap};
use std::fs::{self, File};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use anyhow::{Context, Result, ensure};
use arrow::array::{Array, ArrayRef, AsArray, Float64Array, Int64Array, RecordBatch, StringArray};
use arrow::compute::cast;
use arrow::datatypes::{DataType, Float64Type, Int64Type};
use clap::Parser;
use corpus_tools::rows::write_float;
use corpus_tools::shards;
use parquet::arrow::ProjectionMask;
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
use rayon::prelude::*;
use stringzilla::hash_with_seed;

use crate::request_translations_text::{clip_texts, picture_texts, speaks_of_motion, why_unusable};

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

#[derive(Parser)]
#[command(about = "Writes the captions of listed rows as tables of requests for the translator")]
struct Arguments {
    /// The rows: a Parquet file with the columns `shard`, `key`, `start_time` and `first_step`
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

struct Request {
    /// The first step that draws the row; the rows that none draws come last.
    step: i64,
    row: usize,
    key: String,
    start_time: Option<f64>,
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

/// The first steps of a shard's listed rows, by what names a row: its key, and for a clip its
/// start.
type Listed = HashMap<String, i64>;

fn name_row(key: &str, start_time: Option<f64>) -> String {
    let mut name = key.to_string();
    if let Some(start_time) = start_time {
        name.push('@');
        write_float(start_time, &mut name);
    }
    name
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

fn number(column: &Option<ArrayRef>, row: usize) -> Option<f64> {
    column.as_ref().filter(|column| column.is_valid(row)).map(|column| column.as_primitive::<Float64Type>().value(row))
}

fn read_list(path: &Path) -> Result<BTreeMap<String, Listed>> {
    let mut listed = BTreeMap::<String, Listed>::new();
    for batch in read(path, &["shard", "key", "start_time", "first_step"])? {
        let required = |name: &str, kind| column(&batch, name, &kind)?.with_context(|| format!("no column {name}"));
        let (shards, keys) = (required("shard", DataType::Utf8)?, required("key", DataType::Utf8)?);
        let (starts, steps) =
            (column(&batch, "start_time", &DataType::Float64)?, required("first_step", DataType::Int64)?);
        for row in 0..batch.num_rows() {
            let step = if steps.is_valid(row) { steps.as_primitive::<Int64Type>().value(row) } else { i64::MAX };
            let name = name_row(keys.as_string::<i32>().value(row), number(&starts, row));
            let shard = shards.as_string::<i32>().value(row);
            ensure!(!shard.contains("/test/"), "{shard} is a test");
            let first = listed.entry(shard.to_string()).or_default().entry(name).or_insert(step);
            *first = step.min(*first);
        }
    }
    Ok(listed)
}

/// Languages that the row lacks, drawn by weight from its name alone.
fn draw(name: &str, count: usize, is_taken: impl Fn(&str) -> bool) -> Vec<&'static str> {
    let seed = hash_with_seed(name, SEED);
    let mut ranked: Vec<_> = LANGUAGES
        .iter()
        .filter(|(language, _)| !is_taken(language))
        .map(|&(language, weight)| {
            let uniform = (hash_with_seed(language, seed) as f64 + 1.0) / (u64::MAX as f64 + 2.0);
            (-uniform.ln() / weight, language)
        })
        .collect();
    ranked.sort_by(|one, other| one.0.total_cmp(&other.0));
    ranked.into_iter().take(count).map(|(_, language)| language).collect()
}

/// The languages to request for a row: those of the other translators, then new ones up to the
/// least number.
fn missing_languages(name: &str, best: &[&str], others: &[&str], without: &[String]) -> Vec<String> {
    let is_kept = |language: &str| without.iter().any(|kept| kept == language);
    let mut missing: Vec<String> = Vec::new();
    for language in others {
        if !is_kept(language) && !best.contains(language) && !missing.iter().any(|known| known == language) {
            missing.push(language.to_string());
        }
    }
    let held = best.iter().filter(|language| !is_kept(language)).count() + missing.len();
    let drawn = draw(name, LANGUAGES_IN_ROW.saturating_sub(held), |language| {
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
    (offsets[row] as usize..offsets[row + 1] as usize)
        .filter(|&at| values.is_valid(at))
        .map(|at| values.value(at))
        .collect()
}

/// The captions of a row that are worth translating, in an order drawn from its name; those of a
/// clip that speak of motion come first.
fn row_texts(name: &str, set: &str, captions: [&[&str]; 4], is_clip: bool) -> Vec<String> {
    let [clip, originals, descriptions, more_descriptions] = captions;
    let mut texts = if is_clip {
        clip_texts(clip)
    } else {
        let originals = if NOT_CAPTIONS.contains(&set) { &[] } else { originals };
        let descriptions: Vec<_> =
            [descriptions, more_descriptions].iter().filter_map(|texts| texts.first().copied()).collect();
        picture_texts(originals, &descriptions, MULTILINGUAL.contains(&set))
    };
    let seed = hash_with_seed(name, SEED);
    texts.sort_by_cached_key(|text| (is_clip && !speaks_of_motion(text), hash_with_seed(text, seed)));
    texts
}

fn read_shard(root: &Path, name: &str, listed: &Listed, without: &[String]) -> Result<Shard> {
    const CAPTIONS: [&str; 4] =
        ["captions", "original_caption_english", "qwen3vl8b_caption_english", "qwen35_caption_english"];
    let path = root.join(name);
    let set = name.split('/').next().unwrap();
    let columns: Vec<_> = ["key", "start_time", BEST].into_iter().chain(OTHERS).chain(CAPTIONS).collect();
    let batches = shards::retry(&path, || read(&path, &columns))?;
    let mut shard = Shard { name: name.to_string(), ..Shard::default() };
    let mut found = HashMap::new();
    for batch in batches {
        let lists = DataType::new_list(DataType::Utf8, true);
        let keys = column(&batch, "key", &DataType::Utf8)?.context("no column key")?;
        let starts = column(&batch, "start_time", &DataType::Float64)?;
        let [best, second, third] = [BEST, OTHERS[0], OTHERS[1]].map(|name| column(&batch, name, &lists));
        let (best, second, third) = (best?, second?, third?);
        let captions = CAPTIONS.map(|name| column(&batch, name, &lists));
        let captions = captions.into_iter().collect::<Result<Vec<_>>>()?;
        for at in 0..batch.num_rows() {
            let (key, start_time) = (keys.as_string::<i32>().value(at), number(&starts, at));
            let name = name_row(key, start_time);
            let Some(&step) = listed.get(&name) else { continue };
            if found.insert(name.clone(), ()).is_some() {
                *shard.counts.entry("rows with the name of another").or_default() += 1;
                continue;
            }
            let others = [strings(&second, at), strings(&third, at)].concat();
            let best = strings(&best, at);
            let languages = missing_languages(&name, &best, &others, without);
            if languages.is_empty() {
                *shard.counts.entry("rows that lack nothing").or_default() += 1;
                continue;
            }
            let captions: Vec<_> = captions.iter().map(|lists| strings(lists, at)).collect();
            let texts = row_texts(
                &name,
                set,
                [&captions[0], &captions[1], &captions[2], &captions[3]],
                batch.column_by_name("captions").is_some(),
            );
            if texts.is_empty() {
                *shard.counts.entry("rows without a usable caption").or_default() += 1;
                let captions = captions.concat();
                *shard.unusable.entry(why_unusable(&captions, MULTILINGUAL.contains(&set))).or_default() += 1;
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
                let (row, key, text) = (shard.rows + at, key.to_string(), text.clone());
                shard.requests.push(Request { step, row, key, start_time, language, text });
            }
        }
        shard.rows += batch.num_rows();
    }
    *shard.counts.entry("rows not found").or_default() += listed.len() - found.len();
    Ok(shard)
}

fn write_table(path: &Path, requests: &[(&Shard, &Request)]) -> Result<u64> {
    let texts = |text: fn(&(&Shard, &Request)) -> String| {
        Arc::new(StringArray::from_iter_values(requests.iter().map(text))) as ArrayRef
    };
    let numbers = |number: fn(&(&Shard, &Request)) -> usize| {
        Arc::new(Int64Array::from_iter_values(requests.iter().map(|request| number(request) as i64))) as ArrayRef
    };
    let starts = Float64Array::from_iter(requests.iter().map(|(_, request)| request.start_time));
    let batch = RecordBatch::try_from_iter_with_nullable([
        ("name", texts(|(shard, _)| shard.name.clone()), false),
        ("rows", numbers(|(shard, _)| shard.rows), false),
        ("row", numbers(|(_, request)| request.row), false),
        ("key", texts(|(_, request)| name_row(&request.key, request.start_time)), false),
        ("start_time", Arc::new(starts), true),
        ("language", texts(|(_, request)| request.language.clone()), false),
        ("text", texts(|(_, request)| request.text.clone()), false),
    ])?;
    fs::create_dir_all(path.parent().context("no folder")?)?;
    let mut writer = shards::writer(File::create_new(path)?, batch.schema(), requests.len())?;
    writer.write(&batch)?;
    writer.close()?;
    Ok(fs::metadata(path)?.len())
}

fn main() -> Result<()> {
    let arguments = Arguments::parse();
    let start = Instant::now();
    let listed = read_list(&arguments.rows)?;
    println!("{} rows listed in {} shards", listed.values().map(HashMap::len).sum::<usize>(), listed.len());
    let shards: Vec<Shard> = listed
        .par_iter()
        .map(|(name, listed)| read_shard(&arguments.root, name, listed, &arguments.without))
        .collect::<Result<_>>()?;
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
    let bytes: u64 = requests
        .par_chunks(arguments.requests)
        .enumerate()
        .map(|(table, requests)| {
            let name = format!("{table:05}/captions-{:02}.parquet", table / TABLES_IN_NAME);
            write_table(&arguments.output.join(name), requests)
        })
        .sum::<Result<_>>()?;
    println!(
        "{} requests in {} tables, {bytes} bytes, {:.0} s, peak memory {}",
        requests.len(),
        requests.len().div_ceil(arguments.requests),
        start.elapsed().as_secs_f64(),
        shards::peak_memory()?
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_row_gets_its_old_languages_again_and_new_ones_up_to_two() {
        let without = ["mi".to_string()];
        assert_eq!(missing_languages("a", &["de"], &["fr", "de"], &without), ["fr"]);
        let topped = missing_languages("a", &[], &["fr", "mi"], &without);
        assert_eq!((topped.len(), topped[0].as_str()), (2, "fr"));
        assert!(missing_languages("a", &["de", "fr"], &["mi"], &without).is_empty());
    }

    #[test]
    fn languages_are_drawn_by_weight_from_the_name_alone() {
        assert_eq!(draw("a", 5, |_| false), draw("a", 5, |_| false));
        let count =
            |language| (0..20_000).filter(|at| draw(&at.to_string(), 1, |_| false) == [language]).count() as f64;
        let ratio = count("bn") / count("de");
        assert!((1.6..2.4).contains(&ratio), "{ratio}");
    }

    #[test]
    fn a_clip_is_named_with_its_start() {
        assert_eq!((name_row("a", Some(25.0)), name_row("a", None)), ("a@25.0".to_string(), "a".to_string()));
    }
}
