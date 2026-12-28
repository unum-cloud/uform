//! WebFAQ: questions that pages answer about themselves, in many languages.
//!
//! Its sets are made from its first two releases, `v1` and `v2` of a `webfaq` folder among the
//! downloads:
//!
//! - `webfaq` pairs a question with its answer, four languages whole from the second release and
//!   the others as the first one drew them;
//! - `webfaq-aligned` holds the second release's questions and answers in two languages at once;
//! - `webfaq-negatives` gives a question its answer and up to 50 answers that are wrong.
//!
//! File: scripts/datasets/webfaq.rs
//! Author: Ash Vardanian
//! Date: December 27, 2026

use std::fs::File;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use anyhow::{Context, Result, ensure};
use arrow::array::{Array, ArrayRef, AsArray, Float64Array, ListBuilder, RecordBatch, StringArray, StringBuilder};
use arrow::datatypes::Float64Type;
use forkunion as fu;

use crate::library::downloads_and_row_readers::{
    Dataset, Folders, PAIRS_IN_GROUP, Reader, Set, batches, glob_paths, strings,
};
use crate::library::parquet_and_tar_shards;
use crate::library::worker_pools_and_footprint::try_fold;

pub const DATASET: Dataset = Dataset {
    name: "webfaq",
    sources: &[],
    sets: &[
        Set { name: "webfaq", folder: "webfaq", reader: Reader::Shards(webfaq_pairs) },
        Set { name: "webfaq-aligned", folder: "webfaq-aligned", reader: Reader::Shards(webfaq_aligned) },
        Set { name: "webfaq-negatives", folder: "webfaq-negatives", reader: Reader::Shards(webfaq_negatives) },
    ],
};

/// Taken whole from the second release, the rest as the first one drew them.
const WEBFAQ_WHOLE: [&str; 4] = ["heb", "kor", "tha", "tur"];

/// The two-letter codes, and `hbs`, `kur` and the like as their macrolanguages.
const SHORT_NAMES: &str = "afr af amh am ara ar asm as aze az bak ba bel be ben bn bos bs bre br bul bg cat ca ces cs \
cym cy dan da deu de div dv ell el eng en epo eo est et eus eu fas fa fin fi fra fr fry fy gla gd gle ga glg gl guj gu \
hat ht hbs sh heb he hin hi hrv hr hun hu hye hy ind id isl is ita it jav jv jpn ja kan kn kat ka kaz kk khm km kir ky \
kor ko kur ku lao lo lat la lav lv lit lt ltz lb mal ml mar mr mkd mk mlg mg mlt mt mon mn msa ms mya my nep ne nld nl \
nno nn nor no ori or pan pa pol pl por pt pus ps que qu ron ro rus ru san sa sin si slk sk slv sl snd sd som so spa es \
sqi sq srp sr sun su swa sw swe sv tam ta tat tt tel te tgk tg tgl tl tha th tuk tk tur tr uig ug ukr uk urd ur uzb uz \
vie vi yid yi yor yo zho zh";

/// A question's own answer scores at least this, and a wrong one under half of what the right one
/// does.
const LOWEST_SCORE: f64 = 0.5;
const FEWEST_NEGATIVES: usize = 7;
const WEBFAQ_NEGATIVES: usize = 50;

/// The two-letter name of a language, or the three letters where there are no two.
fn short_name(language: &str) -> &str {
    let mut names = SHORT_NAMES.split(' ');
    while let Some(long) = names.next() {
        let short = names.next().unwrap_or(long);
        if long == language {
            return short;
        }
    }
    language
}

/// The subset and the number of a shard, as `aligned-eng-lao` and `00000`.
fn shard_name(path: &Path) -> Result<(&str, &str)> {
    path.file_stem().and_then(|name| name.to_str()).and_then(|name| name.rsplit_once('-')).context("no shard name")
}

/// Rewrites each shard on its own, in its order; returns the rows read and written.
fn rewrite_each_shard(
    paths: &[PathBuf],
    columns: &[&str],
    output: impl Fn(&str, &str) -> PathBuf + Sync,
    pool: &mut fu::ThreadPool,
    change: impl Fn(RecordBatch) -> Result<RecordBatch> + Sync,
) -> Result<(usize, usize)> {
    let mut counts = vec![(0, 0); pool.threads_count()];
    try_fold(pool, paths.len(), &mut counts, |counts, at| {
        let path = &paths[at];
        let (subset, shard) = shard_name(path)?;
        let (mut read, mut written, mut out) = (0, 0, None);
        for batch in batches(path, columns)? {
            let batch = batch?;
            read += batch.num_rows();
            let batch = change(batch)?;
            written += batch.num_rows();
            if out.is_none() {
                out = Some(parquet_and_tar_shards::writer(
                    File::create_new(output(subset, shard))?,
                    batch.schema(),
                    PAIRS_IN_GROUP,
                )?);
            }
            out.as_mut().unwrap().write(&batch)?;
        }
        out.with_context(|| format!("{} is empty", path.display()))?.close()?;
        *counts = (counts.0 + read, counts.1 + written);
        Ok(())
    })?;
    Ok(counts.into_iter().fold((0, 0), |sums, counts| (sums.0 + counts.0, sums.1 + counts.1)))
}

fn webfaq_pairs(folders: &Folders, pool: &mut fu::ThreadPool) -> Result<(usize, usize)> {
    let &Folders { download, output, .. } = folders;
    let mut paths = glob_paths(download, "v1/train/*.parquet")?;
    let is_whole = |path: &PathBuf| shard_name(path).is_ok_and(|(language, _)| WEBFAQ_WHOLE.contains(&language));
    paths.retain(|path| !is_whole(path));
    for language in WEBFAQ_WHOLE {
        paths.extend(glob_paths(download, &format!("v2/train/{language}-*.parquet"))?);
    }
    let folder = parquet_and_tar_shards::train_folder(output, "webfaq", "v3")?;
    let name = |language: &str, shard: &str| folder.join(format!("{}-{shard}.parquet", short_name(language)));
    rewrite_each_shard(&paths, &["question", "answer"], name, pool, |batch| {
        ensure!(batch.columns().iter().all(|column| column.null_count() == 0), "a pair without a text");
        Ok(batch)
    })
}

fn webfaq_aligned(folders: &Folders, pool: &mut fu::ThreadPool) -> Result<(usize, usize)> {
    let &Folders { download, output, .. } = folders;
    let paths = glob_paths(download, "v2/train/aligned-*.parquet")?;
    let folder = parquet_and_tar_shards::train_folder(output, "webfaq-aligned", "v1")?;
    let name = |subset: &str, shard: &str| {
        let languages: Vec<&str> = subset.split('-').skip(1).map(short_name).collect();
        folder.join(format!("{}-{shard}.parquet", languages.join("-")))
    };
    rewrite_each_shard(&paths, &[], name, pool, |batch| {
        let schema = batch.schema();
        let renamed = schema.fields().iter().zip(batch.columns()).map(|(field, column)| {
            let column = match field.name().as_str() {
                "language1" | "language2" => {
                    let short = column.as_string::<i32>().iter().map(|language| language.map(short_name));
                    Arc::new(short.collect::<StringArray>()) as ArrayRef
                }
                _ => column.clone(),
            };
            (field.name().clone(), column, true)
        });
        Ok(RecordBatch::try_from_iter_with_nullable(renamed.collect::<Vec<_>>())?)
    })
}

/// Without the questions whose own answer scores low, and without the wrong answers that may be
/// right.
fn webfaq_negatives(folders: &Folders, pool: &mut fu::ThreadPool) -> Result<(usize, usize)> {
    let &Folders { download, output, .. } = folders;
    let paths = glob_paths(download, "v2/train/negatives-*.parquet")?;
    let folder = parquet_and_tar_shards::train_folder(output, "webfaq-negatives", "v1")?;
    let name = |subset: &str, shard: &str| {
        let language = subset.trim_start_matches("negatives-");
        folder.join(format!("{}-{shard}.parquet", short_name(language)))
    };
    rewrite_each_shard(&paths, &[], name, pool, |batch| {
        let (queries, positives) = (strings(&batch, "query")?, strings(&batch, "positive")?);
        let column = |name: &str| batch.column_by_name(name).with_context(|| format!("no column {name}"));
        let scores = column("positive_score")?.as_primitive::<Float64Type>();
        let (texts, text_scores) = (column("negatives")?.as_list::<i32>(), column("negative_scores")?.as_list::<i32>());
        let mut kept = Vec::new();
        let (mut negatives, mut negative_scores) =
            (ListBuilder::new(StringBuilder::new()), ListBuilder::new(Float64Array::builder(0)));
        for row in (0..batch.num_rows()).filter(|&row| scores.value(row) >= LOWEST_SCORE) {
            let (texts, text_scores) = (texts.value(row), text_scores.value(row));
            let (texts, text_scores) = (texts.as_string::<i32>(), text_scores.as_primitive::<Float64Type>().values());
            let mut chosen: Vec<usize> = (0..texts.len())
                .filter(|&at| text_scores[at] < scores.value(row) / 2.0 && texts.value(at) != positives.value(row))
                .collect();
            if chosen.len() < FEWEST_NEGATIVES {
                continue;
            }
            chosen.sort_by(|&left, &right| text_scores[right].total_cmp(&text_scores[left]));
            for &at in chosen.iter().take(WEBFAQ_NEGATIVES) {
                negatives.values().append_value(texts.value(at));
                negative_scores.values().append_value(text_scores[at]);
            }
            negatives.append(true);
            negative_scores.append(true);
            kept.push(row);
        }
        let texts = |from: &arrow::array::LargeStringArray| {
            Arc::new(StringArray::from_iter_values(kept.iter().map(|&row| from.value(row)))) as ArrayRef
        };
        Ok(RecordBatch::try_from_iter_with_nullable([
            ("query", texts(&queries), true),
            ("positive", texts(&positives), true),
            (
                "positive_score",
                Arc::new(Float64Array::from_iter_values(kept.iter().map(|&row| scores.value(row)))),
                true,
            ),
            ("negatives", Arc::new(negatives.finish()), true),
            ("negative_scores", Arc::new(negative_scores.finish()), true),
        ])?)
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_language_has_two_letters_where_they_exist() {
        assert_eq!(["kor", "hbs", "zho", "ceb"].map(short_name), ["ko", "sh", "zh", "ceb"]);
        assert_eq!(SHORT_NAMES.split(' ').count() % 2, 0);
    }
}
