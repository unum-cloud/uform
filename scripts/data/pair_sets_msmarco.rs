//! Questions of MS MARCO, each with the passage that answers it and the closest ones that do not.
//!
//! File: scripts/data/pair_sets_msmarco.rs
//! Author: Ash Vardanian
//! Date: December 27, 2026

use std::collections::HashMap;
use std::fs::File;
use std::path::Path;
use std::sync::Arc;

use anyhow::{Context, Result};
use arrow::array::{ArrayRef, AsArray, LargeStringArray, ListBuilder, RecordBatch, StringArray, StringBuilder};
use arrow::datatypes::Int64Type;
use corpus_tools::shards::{train_folder, writer};
use rayon::prelude::*;

use crate::pair_sets_draw::rank;
use crate::pair_sets_sources::{batches, files, strings};

const NEGATIVES: usize = 50;
const ROWS_IN_SHARD: usize = 25_000;
const ROWS_IN_GROUP: usize = 1_000;

struct Texts {
    parts: Vec<LargeStringArray>,
    places: HashMap<u32, (u32, u32)>,
}

impl Texts {
    fn read(pattern: &Path, [id, text]: [&str; 2]) -> Result<Self> {
        let parts = files(pattern)?.into_par_iter().map(|path| {
            let parts = batches(&path, &[id, text])?.map(|batch| {
                let batch = batch?;
                Ok((strings(&batch, id)?, strings(&batch, text)?))
            });
            parts.collect::<Result<Vec<_>>>()
        });
        let parts: Vec<_> = parts.collect::<Result<Vec<_>>>()?.into_iter().flatten().collect();
        let mut places = HashMap::new();
        for (part, (ids, _)) in parts.iter().enumerate() {
            for (row, id) in ids.iter().enumerate() {
                places.insert(id.context("no id")?.parse()?, (part as u32, row as u32));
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
pub fn build(sources: &Path, output: &Path) -> Result<(usize, usize)> {
    let source = sources.join("sentence-transformers--msmarco");
    let queries = Texts::read(&source.join("queries/*.parquet"), ["query_id", "query"])?;
    let passages = Texts::read(&source.join("corpus/*.parquet"), ["passage_id", "passage"])?;
    let read = files(&source.join("labeled-list/*.parquet"))?.into_par_iter().map(|path| {
        let mut questions = Vec::new();
        for batch in batches(&path, &[])? {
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
                let negatives = of(0).take(NEGATIVES).map(|at| Ok(documents.value(at).parse()?));
                questions.push((id, positive, negatives.collect::<Result<Vec<u32>>>()?));
            }
        }
        Ok(questions)
    });
    let read: Vec<_> = read.collect::<Result<Vec<_>>>()?.into_iter().flatten().collect();
    let total = read.len();
    let ranked = read.into_iter().filter_map(|(id, positive, negatives)| Some((id, positive?, negatives)));
    let mut questions = ranked
        .map(|(id, positive, negatives)| {
            Ok(Question { rank: rank(&[queries.get(id)?, passages.get(positive)?]), id, positive, negatives })
        })
        .collect::<Result<Vec<_>>>()?;
    questions.sort_unstable_by_key(|question| question.rank);
    questions.dedup_by_key(|question| question.rank);

    let folder = train_folder(output, "msmarco", "v1")?;
    questions.par_chunks(ROWS_IN_SHARD).enumerate().try_for_each(|(shard, questions)| -> Result<()> {
        let mut out = None;
        for questions in questions.chunks(ROWS_IN_GROUP) {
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
                out = Some(writer(File::create_new(&path)?, batch.schema(), ROWS_IN_GROUP)?);
            }
            out.as_mut().unwrap().write(&batch)?;
        }
        out.context("an empty shard")?.close()?;
        Ok(())
    })?;
    Ok((total, questions.len()))
}
