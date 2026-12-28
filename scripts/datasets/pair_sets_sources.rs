//! The pairs of every downloaded source, offered to a draw.
//!
//! File: scripts/datasets/pair_sets_sources.rs
//! Author: Ash Vardanian
//! Date: December 27, 2026

use std::borrow::Cow;
use std::fs::File;
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, ensure};
use arrow::array::{Array, AsArray, BooleanArray, LargeStringArray, RecordBatch};
use arrow::compute::cast;
use arrow::datatypes::DataType;
use parquet::arrow::ProjectionMask;
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
use rayon::prelude::*;

use crate::pair_sets_draw::Draw;

const LINES: usize = 65_536;

pub fn files(pattern: &Path) -> Result<Vec<PathBuf>> {
    let paths = glob::glob(pattern.to_str().context("the glob is not UTF-8")?)?;
    let paths = paths.collect::<Result<Vec<_>, _>>()?;
    ensure!(!paths.is_empty(), "nothing matches {}", pattern.display());
    Ok(paths)
}

/// The batches of some columns of a Parquet file, or of all.
pub fn batches(path: &Path, columns: &[&str]) -> Result<impl Iterator<Item = Result<RecordBatch>> + use<>> {
    let builder =
        ParquetRecordBatchReaderBuilder::try_new(File::open(path)?).with_context(|| path.display().to_string())?;
    let mask = match columns {
        [] => ProjectionMask::all(),
        columns => ProjectionMask::columns(builder.parquet_schema(), columns.iter().copied()),
    };
    Ok(builder.with_projection(mask).with_batch_size(8192).build()?.map(|batch| Ok(batch?)))
}

pub fn strings(batch: &RecordBatch, name: &str) -> Result<LargeStringArray> {
    let column = batch.column_by_name(name).with_context(|| format!("no column {name}"))?;
    Ok(cast(column, &DataType::LargeUtf8)?.as_string::<i64>().clone())
}

/// Both columns of every row of the Parquet files.
fn offer_columns(draw: &Draw, pattern: &Path, [anchor, positive]: [&str; 2]) -> Result<()> {
    files(pattern)?.par_iter().try_for_each(|path| {
        for batch in batches(path, &[anchor, positive])? {
            let batch = batch?;
            let (anchors, positives) = (strings(&batch, anchor)?, strings(&batch, positive)?);
            draw.offer(anchors.iter().zip(positives.iter()).filter_map(|(anchor, positive)| anchor.zip(positive)));
        }
        Ok(())
    })
}

pub fn s2orc(draw: &Draw, sources: &Path) -> Result<()> {
    let pattern = sources.join("sentence-transformers--s2orc/abstract-citation-pair/*.parquet");
    offer_columns(draw, &pattern, ["abstract", "citation"])
}

pub fn github_typo(draw: &Draw, sources: &Path) -> Result<()> {
    offer_columns(draw, &sources.join("chirunder--github_typo_corrections/data/*.parquet"), ["text", "correction"])
}

/// The text of a post as shown: characters stand for their codes, and without `keeps_tags` a link
/// keeps only its text.
fn shown(html: &str, keeps_tags: bool) -> String {
    let mut out = String::with_capacity(html.len());
    let mut rest = html;
    while let Some(at) = rest.find(['<', '&']) {
        out.push_str(&rest[..at]);
        rest = &rest[at..];
        let end = rest.find(if rest.starts_with('<') { '>' } else { ';' });
        let Some(end) = end.filter(|&end| rest.starts_with('<') || end <= 10) else {
            out.push_str(&rest[..1]);
            rest = &rest[1..];
            continue;
        };
        let name = &rest[1..end];
        if rest.starts_with('<') && keeps_tags {
            out.push_str(&rest[..=end]);
        } else if rest.starts_with('<') {
            out.push_str(if name == "p" { "\n" } else { "" });
        } else {
            let code = name.strip_prefix("#x").map(|digits| u32::from_str_radix(digits, 16));
            let code = code.or_else(|| name.strip_prefix('#').map(str::parse));
            match (name, code) {
                (_, Some(Ok(code))) => out.extend(char::from_u32(code)),
                ("amp", _) => out.push('&'),
                ("lt", _) => out.push('<'),
                ("gt", _) => out.push('>'),
                ("quot", _) => out.push('"'),
                _ => out.push_str(&rest[..=end]),
            }
        }
        rest = &rest[end + 1..];
    }
    out + rest
}

/// The posts that have a text of their own, by their title.
pub fn hackernews(draw: &Draw, sources: &Path) -> Result<()> {
    files(&sources.join("OpenPipe--hacker-news/data/*.parquet"))?.par_iter().try_for_each(|path| {
        for batch in batches(path, &["type", "title", "text", "deleted", "dead"])? {
            let batch = batch?;
            let [kinds, titles, texts] = ["type", "title", "text"].map(|name| strings(&batch, name));
            let (kinds, titles, texts) = (kinds?, titles?, texts?);
            let flags = ["deleted", "dead"].map(|name| batch.column_by_name(name).context("no flag"));
            let [deleted, dead] = flags.map(|flag| flag.map(|column| column.as_boolean().clone()));
            let (deleted, dead) = (deleted?, dead?);
            let is_set = |flags: &BooleanArray, row| flags.is_valid(row) && flags.value(row);
            let posts: Vec<(String, String)> = (0..batch.num_rows())
                .filter(|&row| kinds.is_valid(row) && kinds.value(row) == "story")
                .filter(|&row| titles.is_valid(row) && texts.is_valid(row))
                .filter(|&row| !is_set(&deleted, row) && !is_set(&dead, row))
                .map(|row| (shown(titles.value(row), false), shown(texts.value(row), false)))
                .collect();
            draw.offer(posts.iter().map(|(title, text)| (title.as_str(), text.as_str())));
        }
        Ok(())
    })
}

/// Calls `visit` with blocks of the lines.
fn for_each_block(mut lines: impl BufRead, mut visit: impl FnMut(&[String]) -> Result<()>) -> Result<()> {
    let mut block = Vec::new();
    loop {
        let mut line = String::new();
        let is_last = lines.read_line(&mut line)? == 0;
        if !is_last {
            block.push(line);
        }
        if block.len() == LINES || is_last {
            visit(&block)?;
            block.clear();
        }
        if is_last {
            return Ok(());
        }
    }
}

pub fn stackexchange(draw: &Draw, sources: &Path) -> Result<()> {
    let paths = files(&sources.join("flax-sentence-embeddings--stackexchange_title_body_jsonl/*.jsonl.gz"))?;
    paths.par_iter().with_max_len(1).try_for_each(|path| {
        let lines = BufReader::with_capacity(1 << 20, flate2::read::MultiGzDecoder::new(File::open(path)?));
        for_each_block(lines, |block| {
            let pairs = block.iter().map(|line| {
                let row: serde_json::Value = serde_json::from_str(line)?;
                let texts = row.get("texts").or(row.get("text")).unwrap_or(&row);
                let text = |at: usize| texts.get(at).and_then(|text| text.as_str()).map(str::to_string);
                let (title, body) = text(0).zip(text(1)).context("no title and body")?;
                Ok((shown(&title, true), shown(&body, true)))
            });
            let pairs = pairs.collect::<Result<Vec<_>>>().with_context(|| path.display().to_string())?;
            draw.offer(pairs.iter().map(|(title, body)| (title.as_str(), body.as_str())));
            Ok(())
        })
    })
}

pub fn c4(draw: &Draw, sources: &Path) -> Result<()> {
    let path = sources.join("liweili--c4_200m/data.zip");
    let open = || -> Result<_> { Ok(zip::ZipArchive::new(BufReader::with_capacity(1 << 20, File::open(&path)?))?) };
    let count = open()?.len();
    (0..count).into_par_iter().with_max_len(1).try_for_each(|at| {
        let mut archive = open()?;
        let entry = archive.by_index(at)?;
        if !entry.name().contains(".tsv") || entry.name().contains("__MACOSX") {
            return Ok(());
        }
        for_each_block(BufReader::with_capacity(1 << 20, entry), |block| {
            draw.offer(block.iter().filter_map(|line| line.trim_end_matches(['\r', '\n']).split_once('\t')));
            Ok(())
        })
    })
}

/// The tokens as a sentence: marks stand beside the word they belong to.
fn join_tokens<'a>(tokens: impl Iterator<Item = (&'a str, &'a str)>) -> String {
    let (mut sentence, mut is_quoting, mut is_glued) = (String::new(), false, true);
    for (written, shown) in tokens {
        let closes =
            matches!(written, "." | "," | ";" | ":" | "!" | "?" | ")" | "]" | "}" | "%" | "…" | "”" | "'s" | "'")
                || written == "\"" && is_quoting;
        if !is_glued && !closes {
            sentence.push(' ');
        }
        sentence.push_str(shown);
        is_glued = matches!(written, "(" | "[" | "{" | "“") || written == "\"" && !is_quoting;
        is_quoting ^= written == "\"";
    }
    sentence
}

/// Whole sentences, as written and as read aloud; the source has a row for each of their tokens.
pub fn google_text_norm(draw: &Draw, sources: &Path) -> Result<()> {
    let path = sources.join("pavanBuduguppa--asr_inverse_text_normalization/en_train.csv");
    let mut sentences: Vec<Vec<(String, String)>> = Vec::new();
    let mut number = String::new();
    for row in csv::Reader::from_path(&path)?.records() {
        let row = row?;
        ensure!(row.len() == 5, "a row of {} fields", row.len());
        if row[0] != number || sentences.is_empty() {
            number = row[0].to_string();
            sentences.push(Vec::new());
        }
        sentences.last_mut().unwrap().push((row[3].to_string(), row[4].to_string()));
    }
    sentences.par_chunks(8192).for_each(|sentences| {
        let pairs = sentences.iter().map(|tokens| {
            let written = join_tokens(tokens.iter().map(|(written, _)| (written.as_str(), written.as_str())));
            (written, join_tokens(tokens.iter().map(|(written, spoken)| (written.as_str(), spoken.as_str()))))
        });
        let pairs: Vec<(Cow<str>, Cow<str>)> = pairs.map(|(written, spoken)| (written.into(), spoken.into())).collect();
        draw.offer(pairs.iter().map(|(written, spoken)| (&**written, &**spoken)));
    });
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_post_reads_as_shown() {
        let html = "I&#x27;m at <a href=\"https:&#x2F;&#x2F;example.org\">the site</a> &amp; R&D; a &lt; b<p>Next";
        assert_eq!(shown(html, false), "I'm at the site & R&D; a < b\nNext");
        assert_eq!(shown("&lt;?php if ($a <b> $c) ?&gt;", true), "<?php if ($a <b> $c) ?>");
    }

    #[test]
    fn marks_stand_beside_their_words() {
        let tokens = ["\"", "2010", "FINA", "(", "final", ")", "\"", "of", "July", "."];
        assert_eq!(join_tokens(tokens.iter().map(|token| (*token, *token))), "\"2010 FINA (final)\" of July.");
    }
}
