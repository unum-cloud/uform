//! Stack Overflow: questions, each with the answer that its asker accepted.
//!
//! Stack Exchange's own archive is fetched, `stackoverflow.com-Posts.7z` of about 23 GB from
//! archive.org, and `7zz` streams its XML, which is never unpacked to disk. The licence of a
//! question and of an answer, a version of CC BY-SA, stands in its row.
//!
//! An answer that readers voted below zero is left out, even if the asker accepted it, as is one
//! too short to say much. The text keeps the words of lists, links and emphasis, leaves out
//! pictures, and marks code as Markdown does. Until they are paired, questions and answers spill
//! into a folder under `--scratch`, which is removed at the end.
//!
//! File: scripts/datasets/stackoverflow.rs
//! Author: Ash Vardanian
//! Date: December 28, 2026

use std::collections::HashSet;
use std::fs::{self, File};
use std::io::{BufRead, BufReader, Read};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::Arc;

use anyhow::{Context, Result, ensure};
use arrow::array::{
    Array, ArrayRef, AsArray, Int64Array, ListBuilder, RecordBatch, StringArray, StringBuilder, UInt32Array,
};
use arrow::compute::{concat, interleave_record_batch, take_record_batch};
use arrow::datatypes::{DataType, Field, Int64Type, SchemaRef};
use forkunion as fu;
use parquet::arrow::ArrowWriter;
use parquet::basic::Compression;
use parquet::file::properties::{EnabledStatistics, WriterProperties};

use crate::library::downloads_and_row_readers::{
    Dataset, Folders, Reader, SHORTEST, Set, Source, batches, rank, rank_after,
};
use crate::library::parquet_and_tar_shards;
use crate::library::text_columns_and_folding::{self};
use crate::library::worker_pools_and_footprint::{map_in_order, try_for_each};

pub const DATASET: Dataset = Dataset {
    name: "stackoverflow",
    sources: &[Source::Address {
        address: "https://archive.org/download/stackexchange/stackoverflow.com-Posts.7z",
        folder: "archive.org--stackexchange",
        size: Some(23_026_928_274),
        sha256: None,
    }],
    sets: &[Set { name: "stackoverflow", folder: "stackoverflow", reader: Reader::Shards(write) }],
};

struct Text<'a> {
    out: &'a mut String,
    /// Where the text begins in `out`.
    start: usize,
    /// What stands before the next word: line breaks, or a space, and then the mark of a list's
    /// item.
    breaks: usize,
    is_spaced: bool,
    is_item: bool,
}

impl Text<'_> {
    fn break_line(&mut self, breaks: usize) {
        self.breaks = self.breaks.max(breaks);
    }

    fn is_empty(&self) -> bool {
        self.out.len() == self.start
    }

    fn separate(&mut self) {
        if !self.is_empty() && self.breaks > 0 {
            self.out.extend(std::iter::repeat_n('\n', self.breaks));
        } else if !self.is_empty() && self.is_spaced {
            self.out.push(' ');
        }
        self.out.push_str(if self.is_item { "- " } else { "" });
        (self.breaks, self.is_spaced, self.is_item) = (0, false, false);
    }

    fn write_words(&mut self, text: &str) {
        for character in text.chars() {
            if character.is_whitespace() {
                self.is_spaced = true;
                continue;
            }
            if self.breaks > 0 || self.is_spaced || self.is_item {
                self.separate();
            }
            self.out.push(character);
        }
    }

    fn write_code(&mut self, code: &str, is_block: bool) {
        if code.trim().is_empty() {
            return;
        }
        if is_block {
            self.break_line(2);
        }
        self.separate();
        if is_block {
            self.out.extend(["```\n", code.trim_matches('\n').trim_end(), "\n```"]);
            self.break_line(2);
        } else {
            self.out.extend(["`", code, "`"]);
        }
    }
}

/// Splits at the first tag: the text before it, its name with the slash of a closing one, and the
/// rest.
fn split_tag(html: &str) -> Option<(&str, &str, &str)> {
    let is_tag = |&(at, _): &(usize, &str)| {
        html[at + 1..].starts_with(|next: char| next.is_ascii_alphabetic() || next == '/' || next == '!')
    };
    let (start, _) = html.match_indices('<').find(is_tag)?;
    let end = start + html[start..].find('>')?;
    let name = html[start + 1..end].split(|next: char| next.is_whitespace()).next()?;
    Some((&html[..start], name.trim_end_matches('/'), &html[end + 1..]))
}

fn write_read_words(text: &mut Text, html: &str, buffer: &mut String) {
    buffer.clear();
    text_columns_and_folding::decode_html_entities_into(html, buffer);
    text.write_words(buffer);
}

/// The words of every element, links and emphasis included, and code as it is. Pictures are left
/// out.
///
/// Appends to `out`, and uses `buffer` for what is read between two tags.
fn read_html(html: &str, buffer: &mut String, out: &mut String) {
    let (start, mut rest) = (out.len(), html);
    let mut text = Text { out, start, breaks: 0, is_spaced: false, is_item: false };
    while let Some((before, name, after)) = split_tag(rest) {
        write_read_words(&mut text, before, buffer);
        rest = after;
        match name {
            "pre" | "code" => {
                let mut depth = 1;
                buffer.clear();
                while depth > 0 {
                    let Some((before, inner, after)) = split_tag(rest) else { break };
                    text_columns_and_folding::decode_html_entities_into(before, buffer);
                    buffer.push_str(if inner == "br" { "\n" } else { "" });
                    depth = if inner == name {
                        depth + 1
                    } else {
                        depth - (inner.strip_prefix('/') == Some(name)) as usize
                    };
                    rest = after;
                }
                if depth > 0 {
                    text_columns_and_folding::decode_html_entities_into(std::mem::take(&mut rest), buffer);
                }
                text.write_code(buffer, name == "pre");
            }
            "li" => {
                text.break_line(1);
                text.is_item = true;
            }
            "/li" | "br" | "tr" | "/tr" => text.break_line(1),
            "td" | "th" => text.is_spaced = true,
            "p" | "/p" | "div" | "/div" | "ul" | "/ul" | "ol" | "/ol" | "blockquote" | "/blockquote" | "hr"
            | "table" | "/table" | "h1" | "h2" | "h3" | "h4" | "h5" | "h6" | "/h1" | "/h2" | "/h3" | "/h4" | "/h5"
            | "/h6" => text.break_line(2),
            _ => {}
        }
    }
    write_read_words(&mut text, rest, buffer);
}

const QUESTIONS_IN_SHARD: usize = if cfg!(test) { 2 } else { 250_000 };
const QUESTIONS_IN_GROUP: usize = if cfg!(test) { 2 } else { 4_000 };
/// The rows of a part of what is spilled.
const QUESTIONS_IN_PART: usize = if cfg!(test) { 3 } else { 250_000 };
/// What is read before its lines are shaped together.
const POSTS_BLOCK: u64 = if cfg!(test) { 1 << 10 } else { 256 << 20 };
/// What the archive calls the two kinds of post.
const QUESTION: &str = "1";
const ANSWER: &str = "2";
const COLUMNS: [&str; 12] = [
    "title",
    "question",
    "answer",
    "tags",
    "question_score",
    "answer_score",
    "question_date",
    "answer_date",
    "question_license",
    "answer_license",
    "question_id",
    "answer_id",
];

/// A question and its accepted answer, by their rows among the spilled ones.
struct Answered {
    rank: u64,
    question: u32,
    answer: u32,
}

/// An accepted answer as its question names it.
struct Accepted {
    answer: i64,
    /// The rank of the question's text, which the pair's rank goes on from.
    rank: u64,
    question: u32,
}

/// What stands before the value of each attribute that is read.
const ID: &str = " Id=\"";
const KIND: &str = " PostTypeId=\"";
const ACCEPTED: &str = " AcceptedAnswerId=\"";
const PARENT: &str = " ParentId=\"";
const SCORE: &str = " Score=\"";
const TITLE: &str = " Title=\"";
const BODY: &str = " Body=\"";
const TAGS: &str = " Tags=\"";
const DATE: &str = " CreationDate=\"";
const LICENSE: &str = " ContentLicense=\"";

/// An attribute of a post, which is one line of XML, still escaped.
fn attribute<'a>(post: &'a str, name: &str) -> Option<&'a str> {
    let start = post.find(name)? + name.len();
    Some(&post[start..start + post[start..].find('"')?])
}

fn number(post: &str, name: &str) -> Result<i64> {
    let value = attribute(post, name).with_context(|| format!("a post has no{name}"))?;
    value.parse().with_context(|| format!("{name}{value}"))
}

/// The buffers that every row of a column uses again.
#[derive(Default)]
struct Buffers {
    value: String,
    html: String,
    words: String,
}

impl Buffers {
    fn read_text(&mut self, post: &str, name: &str) {
        text_columns_and_folding::decode_html_entities_into(
            attribute(post, name).unwrap_or_default().trim(),
            &mut self.value,
        );
    }

    fn read_body(&mut self, post: &str) {
        self.html.clear();
        text_columns_and_folding::decode_html_entities_into(attribute(post, BODY).unwrap_or_default(), &mut self.html);
        read_html(&self.html, &mut self.words, &mut self.value);
    }
}

fn post_column(
    posts: &[&str],
    write: impl Fn(&str, &mut Buffers) + Sync,
    pool: &mut fu::ThreadPool,
) -> Result<ArrayRef> {
    let groups: Vec<&[&str]> = posts.chunks(QUESTIONS_IN_GROUP).collect();
    let parts = map_in_order(pool, groups.len(), |at| {
        let posts = groups[at];
        let (mut values, mut buffers) = (StringBuilder::new(), Buffers::default());
        for post in posts {
            buffers.value.clear();
            write(post, &mut buffers);
            values.append_value(&buffers.value);
        }
        values.finish()
    })?;
    let parts: Vec<&dyn Array> = parts.iter().map(|part| part as &dyn Array).collect();
    Ok(if parts.is_empty() { Arc::new(StringArray::new_null(0)) } else { concat(&parts)? })
}

fn numbers(posts: &[&str], name: &str) -> Result<ArrayRef> {
    let values = posts.iter().map(|post| number(post, name)).collect::<Result<Vec<_>>>()?;
    Ok(Arc::new(Int64Array::from(values)))
}

/// The title stands above the body, as on the page.
fn questions_of(posts: &[&str], pool: &mut fu::ThreadPool) -> Result<RecordBatch> {
    let mut tags = ListBuilder::new(StringBuilder::new()).with_field(Field::new("element", DataType::Utf8, true));
    let mut names = String::new();
    for post in posts {
        names.clear();
        text_columns_and_folding::decode_html_entities_into(attribute(post, TAGS).unwrap_or_default(), &mut names);
        tags.append_value(names.split(['<', '>', '|']).filter(|name| !name.is_empty()).map(Some));
    }
    let question = |post: &str, buffers: &mut Buffers| {
        buffers.read_text(post, TITLE);
        buffers.value.push_str("\n\n");
        buffers.read_body(post);
    };
    Ok(RecordBatch::try_from_iter_with_nullable([
        ("title", post_column(posts, |post, buffers| buffers.read_text(post, TITLE), pool)?, true),
        ("question", post_column(posts, question, pool)?, true),
        ("tags", Arc::new(tags.finish()), true),
        ("question_score", numbers(posts, SCORE)?, true),
        ("question_date", post_column(posts, |post, buffers| buffers.read_text(post, DATE), pool)?, true),
        ("question_license", post_column(posts, |post, buffers| buffers.read_text(post, LICENSE), pool)?, true),
        ("question_id", numbers(posts, ID)?, true),
        ("answer_id", numbers(posts, ACCEPTED)?, true),
    ])?)
}

fn answers_of(posts: &[&str], pool: &mut fu::ThreadPool) -> Result<RecordBatch> {
    Ok(RecordBatch::try_from_iter_with_nullable([
        ("answer", post_column(posts, |post, buffers| buffers.read_body(post), pool)?, true),
        ("answer_score", numbers(posts, SCORE)?, true),
        ("answer_date", post_column(posts, |post, buffers| buffers.read_text(post, DATE), pool)?, true),
        ("answer_license", post_column(posts, |post, buffers| buffers.read_text(post, LICENSE), pool)?, true),
        ("id", numbers(posts, ID)?, true),
    ])?)
}

/// Scratch is read back once or twice and then deleted, so it is quick to write rather than small.
fn spill_writer(file: File, schema: SchemaRef) -> Result<ArrowWriter<File>> {
    let properties = WriterProperties::builder()
        .set_compression(Compression::SNAPPY)
        .set_dictionary_enabled(false)
        .set_statistics_enabled(EnabledStatistics::None)
        .set_max_row_group_row_count(Some(QUESTIONS_IN_GROUP))
        .build();
    Ok(ArrowWriter::try_new(file, schema, Some(properties))?)
}

/// Rows spilled in the order they came, in parts of `QUESTIONS_IN_PART`, and the buckets that
/// hold them by the shard they go to.
struct Parts {
    folder: PathBuf,
    name: &'static str,
    rows: usize,
}

impl Parts {
    fn count(&self) -> usize {
        self.rows.div_ceil(QUESTIONS_IN_PART)
    }

    fn path(&self, part: usize) -> PathBuf {
        self.folder.join(format!("{}-{part:05}.parquet", self.name))
    }

    fn bucket(&self, shard: usize) -> PathBuf {
        self.folder.join(format!("{}-for-{shard:05}.parquet", self.name))
    }
}

/// Parts being written, the last of them open.
struct Spill {
    parts: Parts,
    writer: Option<ArrowWriter<File>>,
}

impl Spill {
    fn new(folder: &Path, name: &'static str) -> Self {
        Self { parts: Parts { folder: folder.to_path_buf(), name, rows: 0 }, writer: None }
    }

    fn write(&mut self, batch: &RecordBatch) -> Result<()> {
        let mut written = 0;
        while written < batch.num_rows() {
            let room = QUESTIONS_IN_PART - self.parts.rows % QUESTIONS_IN_PART;
            if room == QUESTIONS_IN_PART {
                if let Some(writer) = self.writer.take() {
                    writer.close()?;
                }
                let file = File::create_new(self.parts.path(self.parts.rows / QUESTIONS_IN_PART))?;
                self.writer = Some(spill_writer(file, batch.schema())?);
            }
            let rows = room.min(batch.num_rows() - written);
            self.writer.as_mut().unwrap().write(&batch.slice(written, rows))?;
            (written, self.parts.rows) = (written + rows, self.parts.rows + rows);
        }
        Ok(())
    }

    fn finish(self) -> Result<Parts> {
        if let Some(writer) = self.writer {
            writer.close()?;
        }
        Ok(self.parts)
    }
}

/// One pass over the archive: its questions with an accepted answer and the answers that may be
/// accepted, spilled in its order, and the answers the questions accept.
struct Spilled {
    questions: Parts,
    answers: Parts,
    accepted: Vec<Accepted>,
}

/// Spills the questions with an accepted answer and those answers, in one pass. Some answers come
/// before their question, and those are all kept, since it may accept them. One that readers voted
/// below zero is left out, even if the asker accepted it.
fn read_posts(posts: impl Read, folder: &Path, pool: &mut fu::ThreadPool) -> Result<Spilled> {
    let mut posts = BufReader::with_capacity(1 << 20, posts);
    let (mut questions, mut answers) = (Spill::new(folder, "questions"), Spill::new(folder, "answers"));
    let mut accepted = Vec::new();
    let (mut wanted, mut seen) = (HashSet::new(), HashSet::new());
    let mut block = Vec::new();
    loop {
        block.clear();
        posts.by_ref().take(POSTS_BLOCK).read_to_end(&mut block)?;
        posts.read_until(b'\n', &mut block)?;
        if block.is_empty() {
            return Ok(Spilled { questions: questions.finish()?, answers: answers.finish()?, accepted });
        }
        let text = str::from_utf8(&block)?;
        let of_kind = |kind| move |post: &&str| attribute(post, KIND) == Some(kind);
        let lines: Vec<&str> = text.lines().collect();
        let mut asked: Vec<_> = lines.iter().copied().filter(of_kind(QUESTION)).collect();
        for post in &asked {
            seen.insert(number(post, ID)?);
        }
        asked.retain(|post| attribute(post, ACCEPTED).is_some());
        for post in &asked {
            wanted.insert(number(post, ACCEPTED)?);
        }
        let may_be_accepted = |post: &&str| {
            number(post, ID).is_ok_and(|id| wanted.contains(&id))
                || number(post, PARENT).is_ok_and(|question| !seen.contains(&question))
        };
        let given = lines.iter().copied().filter(of_kind(ANSWER));
        let is_voted_down = |post: &&str| number(post, SCORE).is_ok_and(|score| score < 0);
        let given: Vec<_> = given.filter(may_be_accepted).filter(|post| !is_voted_down(post)).collect();
        let asked = questions_of(&asked, pool)?;
        let (texts, answer_ids) =
            (asked["question"].as_string::<i32>(), asked["answer_id"].as_primitive::<Int64Type>());
        let first = questions.parts.rows;
        for row in 0..asked.num_rows() {
            let question = u32::try_from(first + row)?;
            accepted.push(Accepted { answer: answer_ids.value(row), rank: rank(&[texts.value(row)]), question });
        }
        questions.write(&asked)?;
        answers.write(&answers_of(&given, pool)?)?;
    }
}

/// The pairs whose answer is long enough, in the order of their questions, and how many accepted
/// answers are there.
fn pairs_of(answers: &Parts, mut accepted: Vec<Accepted>, pool: &mut fu::ThreadPool) -> Result<(Vec<Answered>, usize)> {
    accepted.sort_unstable_by_key(|accepted| accepted.answer);
    let parts = map_in_order(pool, answers.count(), |part| {
        let (mut pairs, mut found, mut first) = (Vec::new(), 0, part * QUESTIONS_IN_PART);
        for batch in batches(&answers.path(part), &["answer", "id"])? {
            let batch = batch?;
            let (texts, ids) = (batch["answer"].as_string::<i32>(), batch["id"].as_primitive::<Int64Type>());
            for (row, &id) in ids.values().iter().enumerate() {
                let (text, start) = (texts.value(row), accepted.partition_point(|accepted| accepted.answer < id));
                for accepted in accepted[start..].iter().take_while(|accepted| accepted.answer == id) {
                    found += 1;
                    if text.chars().nth(SHORTEST - 1).is_some() {
                        let (rank, question) = (rank_after(accepted.rank, text), accepted.question);
                        pairs.push(Answered { rank, question, answer: u32::try_from(first + row)? });
                    }
                }
            }
            first += batch.num_rows();
        }
        Ok((pairs, found))
    });
    let parts = parts?.into_iter().collect::<Result<Vec<_>>>()?;
    let mut pairs = Vec::with_capacity(parts.iter().map(|(pairs, _)| pairs.len()).sum());
    let found = parts.iter().map(|(_, found)| found).sum();
    parts.into_iter().for_each(|(part, _)| pairs.extend(part));
    pairs.sort_unstable_by_key(|pair| pair.question);
    Ok((pairs, found))
}

/// Spills each row that a pair names into the bucket of the pair's shard, in the order of the rows,
/// which `named` is sorted by.
fn fill_buckets(parts: &Parts, named: &[(u32, u32)], shards: usize) -> Result<()> {
    let mut buckets: Vec<Option<ArrowWriter<File>>> = std::iter::repeat_with(|| None).take(shards).collect();
    let mut rows_of_shards = vec![Vec::new(); shards];
    let (mut named, mut first) = (named.iter().copied().peekable(), 0);
    for part in 0..parts.count() {
        for batch in batches(&parts.path(part), &[])? {
            let batch = batch?;
            let end = first + u32::try_from(batch.num_rows())?;
            while let Some((row, shard)) = named.next_if(|&(row, _)| row < end) {
                rows_of_shards[shard as usize].push(row - first);
            }
            for (shard, rows) in rows_of_shards.iter_mut().enumerate().filter(|(_, rows)| !rows.is_empty()) {
                let rows = take_record_batch(&batch, &UInt32Array::from_iter_values(rows.drain(..)))?;
                let bucket = match &mut buckets[shard] {
                    Some(bucket) => bucket,
                    empty => empty.insert(spill_writer(File::create_new(parts.bucket(shard))?, batch.schema())?),
                };
                bucket.write(&rows)?;
            }
            first = end;
        }
    }
    for bucket in buckets.into_iter().flatten() {
        bucket.close()?;
    }
    Ok(())
}

/// A shard's bucket of one kind of post, and where each of the shard's pairs finds its row there.
struct Bucket {
    batches: Vec<RecordBatch>,
    places: Vec<(usize, usize)>,
}

fn read_bucket(parts: &Parts, shard: usize, pairs: &[Answered], row: fn(&Answered) -> u32) -> Result<Bucket> {
    let batches = batches(&parts.bucket(shard), &[])?.collect::<Result<Vec<_>>>()?;
    let rows: usize = batches.iter().map(RecordBatch::num_rows).sum();
    ensure!(rows == pairs.len(), "{} holds {rows} rows for {} pairs", parts.bucket(shard).display(), pairs.len());
    let mut by_row: Vec<usize> = (0..pairs.len()).collect();
    by_row.sort_unstable_by_key(|&at| row(&pairs[at]));
    let (mut places, mut place) = (vec![(0, 0); pairs.len()], (0, 0));
    for at in by_row {
        while place.1 == batches[place.0].num_rows() {
            place = (place.0 + 1, 0);
        }
        places[at] = place;
        place.1 += 1;
    }
    Ok(Bucket { batches, places })
}

fn write_answered_shard(
    [questions, answers]: [&Parts; 2],
    shard: usize,
    pairs: &[Answered],
    path: &Path,
) -> Result<()> {
    let questions = read_bucket(questions, shard, pairs, |pair| pair.question)?;
    let answers = read_bucket(answers, shard, pairs, |pair| pair.answer)?;
    let groups = questions.places.chunks(QUESTIONS_IN_GROUP).zip(answers.places.chunks(QUESTIONS_IN_GROUP));
    let (questions, answers): (Vec<_>, Vec<_>) = (questions.batches.iter().collect(), answers.batches.iter().collect());
    let mut out = None;
    for (question_places, answer_places) in groups {
        let question = interleave_record_batch(&questions, question_places)?;
        let answer = interleave_record_batch(&answers, answer_places)?;
        let columns = COLUMNS.map(|name| {
            let column = question.column_by_name(name).or(answer.column_by_name(name));
            (name, column.unwrap().clone(), true)
        });
        let batch = RecordBatch::try_from_iter_with_nullable(columns)?;
        if out.is_none() {
            out = Some(parquet_and_tar_shards::writer(File::create_new(path)?, batch.schema(), QUESTIONS_IN_GROUP)?);
        }
        out.as_mut().unwrap().write(&batch)?;
    }
    out.context("an empty shard")?.close()?;
    Ok(())
}

/// Writes the pairs in the order of their ranks and without repeats; returns the questions with an
/// accepted answer and the pairs written.
fn write_answered(spilled: Spilled, output: &Path, pool: &mut fu::ThreadPool) -> Result<(usize, usize)> {
    let Spilled { questions, answers, accepted } = spilled;
    let total = accepted.len();
    let (mut pairs, found) = pairs_of(&answers, accepted, pool)?;
    let long = pairs.len();
    // From the questions' order, this sort keeps the same one of equal pairs on every run.
    pairs.sort_unstable_by_key(|pair| pair.rank);
    pairs.dedup_by_key(|pair| pair.rank);
    println!(
        "stackoverflow: {} of {total} accepted answers are there and not voted below zero, {} are too short, {} pairs are repeats",
        found,
        found - long,
        long - pairs.len()
    );

    let shard_count = pairs.len().div_ceil(QUESTIONS_IN_SHARD);
    let named = |row: fn(&Answered) -> u32| -> Result<Vec<(u32, u32)>> {
        let named = pairs.iter().enumerate().map(|(at, pair)| Ok((row(pair), u32::try_from(at / QUESTIONS_IN_SHARD)?)));
        let mut named = named.collect::<Result<Vec<_>>>()?;
        named.sort_unstable();
        Ok(named)
    };
    let named = [named(|pair| pair.question)?, named(|pair| pair.answer)?];
    let parts = [&questions, &answers];
    try_for_each(pool, parts.len(), |kind| fill_buckets(parts[kind], &named[kind], shard_count))?;
    let folder = parquet_and_tar_shards::train_folder(output, "stackoverflow", "v4")?;
    for (shard, pairs) in pairs.chunks(QUESTIONS_IN_SHARD).enumerate() {
        write_answered_shard(parts, shard, pairs, &folder.join(format!("all-{shard:05}.parquet")))?;
    }
    Ok((total, pairs.len()))
}

/// Returns the questions with an accepted answer and the pairs written.
fn write(&Folders { download, output, scratch, .. }: &Folders, pool: &mut fu::ThreadPool) -> Result<(usize, usize)> {
    let scratch = scratch.context("the set spills into --scratch")?;
    let archive = download.join("stackoverflow.com-Posts.7z");
    fs::create_dir_all(scratch)?;
    let folder = tempfile::Builder::new().prefix("stackoverflow-").tempdir_in(scratch)?;
    let mut unpacker = Command::new("7zz").args(["x", "-so"]).arg(&archive).stdout(Stdio::piped()).spawn()?;
    let spilled = read_posts(unpacker.stdout.take().unwrap(), folder.path(), pool)?;
    ensure!(unpacker.wait()?.success(), "{} does not unpack", archive.display());
    write_answered(spilled, output, pool)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pool(threads: usize) -> fu::ThreadPool {
        crate::library::worker_pools_and_footprint::spawn(std::num::NonZeroUsize::new(threads)).unwrap()
    }

    fn html_text(html: &str) -> String {
        let mut out = String::new();
        read_html(html, &mut String::new(), &mut out);
        out
    }

    #[test]
    fn words_of_every_element_stay() {
        let html = "<p>Use <strong>a <em>pool</em></strong>,\nas\n<a href=\"https://example.org\">the page</a> says:</p>\n\n\
                    <ol>\n<li><p>Open it.</p></li>\n<li>Close <kbd>it</kbd>.</li>\n</ol>\n<p>1 < 2<br>Done</p>";
        assert_eq!(html_text(html), "Use a pool, as the page says:\n\n- Open it.\n\n- Close it.\n\n1 < 2\nDone");
    }

    #[test]
    fn code_stays_as_it_is() {
        let html = "<p>Write <code>&amp;lt;</code>:</p>\n<pre class=\"lang-html\"><code>if a &lt; b:\n    x  = 1\n</code></pre>\n<p>R&amp;D</p>";
        assert_eq!(html_text(html), "Write `&lt;`:\n\n```\nif a < b:\n    x  = 1\n```\n\nR&D");
    }

    #[test]
    fn the_accepted_answers_are_written_in_the_order_of_their_ranks() -> Result<()> {
        let posts = r#"<?xml version="1.0" encoding="utf-8"?>
<posts>
  <row Id="9" PostTypeId="2" ParentId="8" CreationDate="2008-08-01" Score="2" Body="&lt;p&gt;Before its question, and still accepted.&lt;/p&gt;" ContentLicense="CC BY-SA 2.5" />
  <row Id="4" PostTypeId="1" AcceptedAnswerId="7" CreationDate="2008-07-31" Score="5" Body="&lt;p&gt;Is &lt;code&gt;a &amp;lt; b&lt;/code&gt;?&lt;/p&gt;&#xA;" Title="Is &quot;a&quot; less?" Tags="&lt;c#&gt;&lt;math&gt;" ContentLicense="CC BY-SA 4.0" />
  <row Id="6" PostTypeId="2" ParentId="4" CreationDate="2008-07-31" Score="1" Body="&lt;p&gt;No, an answer that was not accepted.&lt;/p&gt;" ContentLicense="CC BY-SA 2.5" />
  <row Id="7" PostTypeId="2" ParentId="4" CreationDate="2008-08-01" Score="9" Body="&lt;p&gt;Yes, &lt;code&gt;a&lt;/code&gt; is less.&lt;/p&gt;" ContentLicense="CC BY-SA 2.5" />
  <row Id="10" PostTypeId="1" AcceptedAnswerId="11" CreationDate="2008-08-02" Score="1" Body="&lt;p&gt;Which answer is voted down?&lt;/p&gt;" Title="Voted down" Tags="&lt;votes&gt;" ContentLicense="CC BY-SA 4.0" />
  <row Id="11" PostTypeId="2" ParentId="10" CreationDate="2008-08-02" Score="-1" Body="&lt;p&gt;This accepted answer is voted below zero.&lt;/p&gt;" ContentLicense="CC BY-SA 2.5" />
  <row Id="12" PostTypeId="1" AcceptedAnswerId="13" CreationDate="2008-08-03" Score="0" Body="&lt;p&gt;Is a short answer kept?&lt;/p&gt;" Title="Short" Tags="" ContentLicense="CC BY-SA 4.0" />
  <row Id="13" PostTypeId="2" ParentId="12" CreationDate="2008-08-03" Score="3" Body="&lt;p&gt;No.&lt;/p&gt;" ContentLicense="CC BY-SA 2.5" />
  <row Id="8" PostTypeId="1" AcceptedAnswerId="9" CreationDate="2008-07-31" Score="5" Body="" Title="Late" Tags="" ContentLicense="CC BY-SA 4.0" />
  <row Id="14" PostTypeId="1" AcceptedAnswerId="15" CreationDate="2008-08-04" Score="2" Body="&lt;p&gt;Asked twice.&lt;/p&gt;" Title="Twice" Tags="&lt;repeats&gt;" ContentLicense="CC BY-SA 4.0" />
  <row Id="15" PostTypeId="2" ParentId="14" CreationDate="2008-08-04" Score="4" Body="&lt;p&gt;The same answer to the same question.&lt;/p&gt;" ContentLicense="CC BY-SA 2.5" />
  <row Id="16" PostTypeId="1" AcceptedAnswerId="17" CreationDate="2008-08-05" Score="1" Body="&lt;p&gt;Asked twice.&lt;/p&gt;" Title="Twice" Tags="&lt;repeats&gt;" ContentLicense="CC BY-SA 4.0" />
  <row Id="17" PostTypeId="2" ParentId="16" CreationDate="2008-08-05" Score="1" Body="&lt;p&gt;The same answer to the same question.&lt;/p&gt;" ContentLicense="CC BY-SA 2.5" />
  <row Id="18" PostTypeId="1" CreationDate="2008-08-06" Score="0" Body="&lt;p&gt;Nothing was accepted.&lt;/p&gt;" Title="Open" Tags="" ContentLicense="CC BY-SA 4.0" />
  <row Id="19" PostTypeId="1" AcceptedAnswerId="20" CreationDate="2008-08-06" Score="7" Body="&lt;pre&gt;&lt;code&gt;x = 1&#xA;&lt;/code&gt;&lt;/pre&gt;" Title="Code &amp; more" Tags="&lt;python&gt;&lt;code&gt;" ContentLicense="CC BY-SA 3.0" />
  <row Id="20" PostTypeId="2" ParentId="19" CreationDate="2008-08-07" Score="0" Body="&lt;p&gt;Zero is not below zero, so this stays.&lt;/p&gt;" ContentLicense="CC BY-SA 3.0" />
  <row Id="21" PostTypeId="1" AcceptedAnswerId="22" CreationDate="2008-08-08" Score="3" Body="&lt;p&gt;One more question for a third shard.&lt;/p&gt;" Title="Third" Tags="&lt;shards&gt;" ContentLicense="CC BY-SA 4.0" />
  <row Id="22" PostTypeId="2" ParentId="21" CreationDate="2008-08-08" Score="5" Body="&lt;p&gt;And one more answer for it.&lt;/p&gt;" ContentLicense="CC BY-SA 4.0" />
</posts>
"#;
        let (scratch, output) = (tempfile::tempdir()?, tempfile::tempdir()?);
        let mut pool = pool(2);
        let counts =
            write_answered(read_posts(posts.as_bytes(), scratch.path(), &mut pool)?, output.path(), &mut pool)?;
        assert_eq!(counts, (8, 5));

        let folder = output.path().join("stackoverflow/v4/train");
        let shards = (0..3).map(|shard| batches(&folder.join(format!("all-{shard:05}.parquet")), &[]));
        let shards = shards.map(|batches| batches?.collect::<Result<Vec<_>>>()).collect::<Result<Vec<_>>>()?;
        assert_eq!(
            shards.iter().map(|shard| shard.iter().map(RecordBatch::num_rows).sum()).collect::<Vec<usize>>(),
            [2, 2, 1]
        );
        assert_eq!(fs::read_dir(&folder)?.count(), 3);

        let mut rows = Vec::new();
        for batch in shards.iter().flatten() {
            let text = |name: &str| batch[name].as_string::<i32>();
            let number = |name: &str| batch[name].as_primitive::<Int64Type>();
            let tags = batch["tags"].as_list::<i32>();
            let (names, offsets) = (tags.values().as_string::<i32>(), tags.value_offsets());
            for row in 0..batch.num_rows() {
                rows.push((
                    text("title").value(row),
                    text("question").value(row),
                    text("answer").value(row),
                    (offsets[row] as usize..offsets[row + 1] as usize).map(|at| names.value(at)).collect::<Vec<_>>(),
                    [number("question_score").value(row), number("answer_score").value(row)],
                    [text("question_date").value(row), text("answer_date").value(row)],
                    [text("question_license").value(row), text("answer_license").value(row)],
                    [number("question_id").value(row), number("answer_id").value(row)],
                ));
            }
        }
        assert!(rows.is_sorted_by_key(|row| rank(&[row.1, row.2])));
        rows.sort_by_key(|row| row.7);
        let expected = [
            (
                "Is \"a\" less?",
                "Is \"a\" less?\n\nIs `a < b`?",
                "Yes, `a` is less.",
                vec!["c#", "math"],
                [5, 9],
                ["2008-07-31", "2008-08-01"],
                ["CC BY-SA 4.0", "CC BY-SA 2.5"],
                [4, 7],
            ),
            (
                "Late",
                "Late\n\n",
                "Before its question, and still accepted.",
                vec![],
                [5, 2],
                ["2008-07-31", "2008-08-01"],
                ["CC BY-SA 4.0", "CC BY-SA 2.5"],
                [8, 9],
            ),
            (
                "Twice",
                "Twice\n\nAsked twice.",
                "The same answer to the same question.",
                vec!["repeats"],
                [2, 4],
                ["2008-08-04", "2008-08-04"],
                ["CC BY-SA 4.0", "CC BY-SA 2.5"],
                [14, 15],
            ),
            (
                "Code & more",
                "Code & more\n\n```\nx = 1\n```",
                "Zero is not below zero, so this stays.",
                vec!["python", "code"],
                [7, 0],
                ["2008-08-06", "2008-08-07"],
                ["CC BY-SA 3.0", "CC BY-SA 3.0"],
                [19, 20],
            ),
            (
                "Third",
                "Third\n\nOne more question for a third shard.",
                "And one more answer for it.",
                vec!["shards"],
                [3, 5],
                ["2008-08-08", "2008-08-08"],
                ["CC BY-SA 4.0", "CC BY-SA 4.0"],
                [21, 22],
            ),
        ];
        assert_eq!(rows, expected);
        Ok(())
    }
}
