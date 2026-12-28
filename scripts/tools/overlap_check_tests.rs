//! The texts of the frozen tests: Parquet files of queries, each beside a tar of its items.
//!
//! File: scripts/tools/overlap_check_tests.rs
//! Author: Ash Vardanian
//! Date: December 27, 2026

use std::collections::{HashMap, HashSet};
use std::fs::{self, File};
use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, ensure};
use arrow::array::{Array, AsArray, RecordBatch};
use arrow::datatypes::UInt64Type;
use corpus_tools::character_references;
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;

use crate::overlap_check_index::{Kind, PIECE, TestText};
use crate::overlap_check_text::count_letters;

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

/// Every text of the test in `<folder>/test`, named by the folder.
///
/// A MIRACL passage is looked for without its title. MIRACL's questions are looked for whole, and
/// those of 30 letters or more also inside longer texts, which leaves out nearly all in Chinese,
/// Japanese, Korean and Telugu.
pub fn read_test(folder: &Path, miracl_sources: &Path) -> Result<Vec<TestText>> {
    let name = folder.file_name().and_then(|name| name.to_str()).context("the test has no name")?;
    let miracl_language = name.strip_prefix("miracl-");
    let bodies = miracl_language.map_or(Ok(HashMap::new()), |language| untitled_passages(miracl_sources, language))?;
    let item_kind = if matches!(name, "scifact" | "nfcorpus") { Kind::Paper } else { Kind::Passage };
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
                    let text = character_references::read(text).unwrap_or_else(|| text.to_string());
                    tests.push(TestText { label, text, kind, longest_whole, function });
                };
                if matches!(modalities.value(row), "text" | "code") {
                    let mut text = vec![0; lengths.value(row) as usize];
                    tar.read_exact_at(&mut text, offsets.value(row))?;
                    let text = std::str::from_utf8(&text)?;
                    match miracl_language {
                        Some(_) => {
                            let body = bodies.get(text).map_or(text, String::as_str);
                            add(format!("{name} passage {item}"), body, Kind::Passage, None);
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
                                add(format!("{name} question"), text, Kind::Question, None);
                                if count_letters(text) >= PIECE {
                                    add(format!("{name} question {item}"), text, Kind::Passage, None);
                                }
                            }
                        } else if function.is_some() {
                            let label = format!("{name} docstring {item} #{place}");
                            add(label, text, Kind::Docstring, function.clone());
                        } else {
                            add(format!("{name} {prefix}{language} query {item} #{place}"), text, Kind::Passage, None);
                        }
                    }
                }
                item += 1;
            }
        }
    }
    Ok(tests)
}
