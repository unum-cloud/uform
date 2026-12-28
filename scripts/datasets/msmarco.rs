//! MS MARCO: questions, each with the passage that answers it and the 50 closest ones that do not.
//!
//! The hub's `sentence-transformers/msmarco` ships three configs that name texts by their numbers:
//!
//! - `labeled-list` has a row for each question, with its `query_id`, the passages retrieved for it
//!   in `doc_ids`, the best first, and in `labels` a 1 for an answer and a 0 for a passage that was
//!   retrieved high but is no answer. These are the hard negatives, so none are mined again here;
//! - `corpus` has the 8.8 million passages, as `passage_id` and `passage`;
//! - `queries` has the questions, as `query_id` and `query`.
//!
//! Its config `triplets` has only numbers and a single negative for each question, so it is not
//! used.
//!
//! A row holds `query`, its first answer as `positive`, and in `negatives` the first 50 passages
//! that are none, the hardest first, so that a loader which takes a few takes the hardest.
//!
//! File: scripts/datasets/msmarco.rs
//! Author: Ash Vardanian
//! Date: July 5, 2026

use std::collections::HashMap;
use std::fs::File;
use std::path::Path;
use std::sync::Arc;

use anyhow::{Context, Result};
use arrow::array::{ArrayRef, AsArray, LargeStringArray, ListBuilder, RecordBatch, StringArray, StringBuilder};
use arrow::datatypes::Int64Type;
use forkunion as fu;

use crate::library::downloads_and_row_readers::{
    Dataset, Folders, Reader, Set, Source, batches, glob_paths, rank, strings,
};
use crate::library::parquet_and_tar_shards;
use crate::library::worker_pools_and_footprint::{map_in_order, try_for_each};

pub const DATASET: Dataset = Dataset {
    name: "msmarco",
    sources: &[Source::Hub {
        repository: "sentence-transformers/msmarco",
        revision: "main",
        patterns: &["queries/*.parquet", "corpus/*.parquet", "labeled-list/*.parquet"],
    }],
    sets: &[Set { name: "msmarco", folder: "msmarco", reader: Reader::Shards(write) }],
};

const MSMARCO_NEGATIVES: usize = 50;
const MSMARCO_IN_SHARD: usize = 25_000;
const MSMARCO_IN_GROUP: usize = 1_000;

/// The queries or the passages of MS MARCO, found by their numbers.
struct MsMarcoTexts {
    parts: Vec<LargeStringArray>,
    places: HashMap<u32, (u32, u32)>,
}

impl MsMarcoTexts {
    fn read(folder: &Path, pattern: &str, [id, text]: [&str; 2], pool: &mut fu::ThreadPool) -> Result<Self> {
        let files = glob_paths(folder, pattern)?;
        let parts = map_in_order(pool, files.len(), |at| {
            let parts = batches(&files[at], &[id, text])?.map(|batch| {
                let batch = batch?;
                Ok((strings(&batch, id)?, strings(&batch, text)?))
            });
            parts.collect::<Result<Vec<_>>>()
        });
        let parts: Vec<_> = parts?.into_iter().collect::<Result<Vec<_>>>()?.into_iter().flatten().collect();
        let mut places = HashMap::new();
        for (part, (ids, _)) in parts.iter().enumerate() {
            for (row, id) in ids.iter().enumerate() {
                places.insert(id.context("no id")?.parse()?, (u32::try_from(part)?, u32::try_from(row)?));
            }
        }
        Ok(Self { parts: parts.into_iter().map(|(_, texts)| texts).collect(), places })
    }

    fn get(&self, id: u32) -> Result<&str> {
        let &(part, row) = self.places.get(&id).with_context(|| format!("no text {id}"))?;
        Ok(self.parts[part as usize].value(row as usize).trim())
    }
}

struct Question {
    rank: u64,
    id: u32,
    positive: u32,
    /// The closest first, as the source ranks them.
    negatives: Vec<u32>,
}

/// Returns the questions of the source and the ones written.
fn write(&Folders { download, output, .. }: &Folders, pool: &mut fu::ThreadPool) -> Result<(usize, usize)> {
    let queries = MsMarcoTexts::read(download, "queries/*.parquet", ["query_id", "query"], pool)?;
    let passages = MsMarcoTexts::read(download, "corpus/*.parquet", ["passage_id", "passage"], pool)?;
    let lists = glob_paths(download, "labeled-list/*.parquet")?;
    let read = map_in_order(pool, lists.len(), |at| {
        let mut questions = Vec::new();
        for batch in batches(&lists[at], &[])? {
            let batch = batch?;
            let ids = strings(&batch, "query_id")?;
            let documents = batch.column_by_name("doc_ids").context("no doc_ids")?.as_list::<i32>().clone();
            let labels = batch.column_by_name("labels").context("no labels")?.as_list::<i32>().clone();
            for row in 0..batch.num_rows() {
                let (documents, labels) = (documents.value(row), labels.value(row));
                let documents = documents.as_string::<i32>();
                let labels = labels.as_primitive::<Int64Type>().values();
                let of = |wanted: i64| (0..labels.len()).filter(move |&at| labels[at] == wanted);
                let id: u32 = ids.value(row).parse()?;
                let positive = of(1).next().map(|at| documents.value(at).parse()).transpose()?;
                let negatives = of(0).take(MSMARCO_NEGATIVES).map(|at| Ok(documents.value(at).parse()?));
                questions.push((id, positive, negatives.collect::<Result<Vec<u32>>>()?));
            }
        }
        Ok(questions)
    });
    let read: Vec<_> = read?.into_iter().collect::<Result<Vec<_>>>()?.into_iter().flatten().collect();
    let total = read.len();
    let ranked = read.into_iter().filter_map(|(id, positive, negatives)| Some((id, positive?, negatives)));
    let mut questions = ranked
        .map(|(id, positive, negatives)| {
            Ok(Question { rank: rank(&[queries.get(id)?, passages.get(positive)?]), id, positive, negatives })
        })
        .collect::<Result<Vec<_>>>()?;
    questions.sort_unstable_by_key(|question| question.rank);
    questions.dedup_by_key(|question| question.rank);

    let folder = parquet_and_tar_shards::train_folder(output, "msmarco", "v4")?;
    let by_shard: Vec<&[Question]> = questions.chunks(MSMARCO_IN_SHARD).collect();
    try_for_each(pool, by_shard.len(), |shard| {
        let mut out = None;
        for questions in by_shard[shard].chunks(MSMARCO_IN_GROUP) {
            let text =
                |texts: Result<Vec<&str>>| Ok::<_, anyhow::Error>(Arc::new(StringArray::from(texts?)) as ArrayRef);
            let mut negatives = ListBuilder::new(StringBuilder::new());
            for question in questions {
                // A passage that the source holds twice would be both the answer and a wrong one.
                let positive = passages.get(question.positive)?;
                for &negative in &question.negatives {
                    let negative = passages.get(negative)?;
                    if negative != positive {
                        negatives.values().append_value(negative);
                    }
                }
                negatives.append(true);
            }
            let batch = RecordBatch::try_from_iter_with_nullable([
                ("query", text(questions.iter().map(|question| queries.get(question.id)).collect())?, true),
                ("positive", text(questions.iter().map(|question| passages.get(question.positive)).collect())?, true),
                ("negatives", Arc::new(negatives.finish()) as ArrayRef, true),
            ])?;
            if out.is_none() {
                let path = folder.join(format!("all-{shard:05}.parquet"));
                out = Some(parquet_and_tar_shards::writer(File::create_new(&path)?, batch.schema(), MSMARCO_IN_GROUP)?);
            }
            out.as_mut().unwrap().write(&batch)?;
        }
        out.context("an empty shard")?.close()?;
        Ok(())
    })?;
    Ok((total, questions.len()))
}
