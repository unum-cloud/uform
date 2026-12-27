//! What names a row: 16 bytes made from its content, equal wherever the content is.
//!
//! File: scripts/data/identities_name.rs
//! Author: Ash Vardanian
//! Date: December 27, 2026

use std::fmt;

use anyhow::{Context, Result, bail, ensure};
use arrow::array::{Array, ArrayRef, AsArray, RecordBatch};
use arrow::compute::cast;
use arrow::datatypes::{DataType, Float64Type, Schema};
use stringzilla::Sha256;

pub type Uuid = [u8; 16];

/// The passage that a translated row was made from. It names the row's source, and is not kept.
pub const ORIGINAL: &str = "source_positive";

/// The columns that hold a text row's positive, in the order they are looked for.
/// Sentence pairs come first, since their English side is the one that other languages share.
const POSITIVES: [&str; 11] = [
    "english",
    "positive",
    "answer",
    "answer1",
    "long_answer",
    "code",
    "document",
    "passage",
    "sentence2",
    "body",
    "text",
];

/// A version 8 UUID of the SHA-256 of the kind, a zero byte and the name.
pub fn uuid(kind: &str, name: &[&[u8]]) -> Uuid {
    let mut state = Sha256::new();
    state.update(kind.as_bytes()).update(&[0]);
    for part in name {
        state.update(part);
    }
    let digest = state.digest();
    let mut uuid: Uuid = digest.as_ref()[..16].try_into().unwrap();
    uuid[6] = uuid[6] & 0x0F | 0x80;
    uuid[8] = uuid[8] & 0x3F | 0x80;
    uuid
}

/// What the rows of a shard are, and so what names them.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Kind {
    Picture,
    /// A part of a film, by its start to the nearest millisecond, halves up.
    Clip,
    Recording,
    /// A passage, a function or a sentence, in the named column.
    Text(String),
    /// A translated passage beside the one it was made from.
    Translation,
}

impl fmt::Display for Kind {
    fn fmt(&self, out: &mut fmt::Formatter) -> fmt::Result {
        match self {
            Kind::Picture => write!(out, "picture"),
            Kind::Clip => write!(out, "clip"),
            Kind::Recording => write!(out, "recording"),
            Kind::Text(column) => write!(out, "text {column}"),
            Kind::Translation => write!(out, "translation"),
        }
    }
}

/// The items and the sources of a shard's rows.
#[derive(Default)]
pub struct Names {
    pub items: Vec<Uuid>,
    pub sources: Vec<Uuid>,
}

impl Kind {
    pub fn of(schema: &Schema, text: Option<&str>) -> Result<Self> {
        let has = |name: &str| schema.column_with_name(name).is_some();
        if let Some(column) = text {
            ensure!(has(column), "no column {column}");
            return Ok(Kind::Text(column.into()));
        }
        if has("mp4") && has("key") && has("start_time") {
            return Ok(Kind::Clip);
        }
        if has("tar_byte_offset") && has("key") {
            return Ok(Kind::Picture);
        }
        if has("audio") {
            return Ok(Kind::Recording);
        }
        if has("positive") && has(ORIGINAL) {
            return Ok(Kind::Translation);
        }
        let column = POSITIVES.into_iter().find(|name| has(name)).context("no column to name its rows by")?;
        Ok(Kind::Text(column.into()))
    }

    pub fn columns(&self) -> Vec<&str> {
        match self {
            Kind::Picture => vec!["key"],
            Kind::Clip => vec!["key", "start_time"],
            Kind::Recording => vec!["audio"],
            Kind::Text(column) => vec![column],
            Kind::Translation => vec!["positive", ORIGINAL],
        }
    }

    /// Names the rows of a batch that holds at least the kind's columns.
    pub fn name(&self, batch: &RecordBatch, names: &mut Names) -> Result<()> {
        let column = |name: &str| batch.column_by_name(name).with_context(|| format!("no column {name}"));
        match self {
            Kind::Picture => {
                let keys = texts(column("key")?)?;
                for row in 0..batch.num_rows() {
                    let file = uuid("file", &[content_hash(&keys, row)?]);
                    names.items.push(file);
                    names.sources.push(file);
                }
            }
            Kind::Clip => {
                let keys = texts(column("key")?)?;
                let starts = cast(column("start_time")?, &DataType::Float64)?;
                let starts = starts.as_primitive::<Float64Type>();
                for row in 0..batch.num_rows() {
                    let video = content_hash(&keys, row)?;
                    ensure!(starts.is_valid(row) && starts.value(row) >= 0.0, "row {row} has no start");
                    let start = ((starts.value(row) * 1000.0).round() as u64).to_string();
                    names.items.push(uuid("clip", &[video, &[0], start.as_bytes()]));
                    names.sources.push(uuid("file", &[video]));
                }
            }
            Kind::Recording => {
                let audio = column("audio")?.as_struct_opt().context("audio is not a struct")?;
                let sound = cast(audio.column_by_name("bytes").context("audio has no bytes")?, &DataType::LargeBinary)?;
                let sound = sound.as_binary::<i64>();
                for row in 0..batch.num_rows() {
                    ensure!(sound.is_valid(row) && !sound.value(row).is_empty(), "row {row} has no sound");
                    let file = uuid("file", &[sound.value(row)]);
                    names.items.push(file);
                    names.sources.push(file);
                }
            }
            Kind::Text(name) => {
                let passages = name_texts(column(name)?).with_context(|| format!("in {name}"))?;
                names.items.extend(&passages);
                names.sources.extend(&passages);
            }
            Kind::Translation => {
                names.items.extend(name_texts(column("positive")?)?);
                names.sources.extend(name_texts(column(ORIGINAL)?)?);
            }
        }
        Ok(())
    }
}

/// Names each row by its text, or by all of its texts where it has a list of them.
fn name_texts(column: &ArrayRef) -> Result<Vec<Uuid>> {
    let lists = column.as_list_opt::<i32>();
    let parts = texts(lists.map_or(column, |lists| lists.values()))?;
    let name = |row: usize| {
        ensure!(column.is_valid(row), "row {row} has no text");
        let range = lists
            .map_or(row..row + 1, |lists| lists.value_offsets()[row] as usize..lists.value_offsets()[row + 1] as usize);
        let parts: Vec<_> = range.map(|at| texts_value(&parts, at)).collect();
        Ok(uuid("text", &[&parts.join(&0u8)]))
    };
    (0..column.len()).map(name).collect()
}

fn texts(column: &ArrayRef) -> Result<ArrayRef> {
    ensure!(
        matches!(
            column.data_type(),
            DataType::Utf8 | DataType::LargeUtf8 | DataType::Utf8View | DataType::Dictionary(..)
        ),
        "a name of {} is no text",
        column.data_type()
    );
    Ok(cast(column, &DataType::LargeUtf8)?)
}

fn texts_value(texts: &ArrayRef, row: usize) -> &[u8] {
    texts.as_string::<i64>().value(row).as_bytes()
}

/// The 16 hexadecimal digits that the corpus stores for a file's content.
fn content_hash(keys: &ArrayRef, row: usize) -> Result<&[u8]> {
    let key = if keys.is_valid(row) { texts_value(keys, row) } else { b"" };
    if key.len() != 16 || !key.iter().all(|digit| matches!(digit, b'0'..=b'9' | b'a'..=b'f')) {
        bail!("the key {:?} of row {row} is no content hash", String::from_utf8_lossy(key));
    }
    Ok(key)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn hex(uuid: Uuid) -> String {
        uuid.iter().map(|byte| format!("{byte:02x}")).collect()
    }

    #[test]
    fn names_match_an_independent_hash() {
        assert_eq!(hex(uuid("file", &[b"001f9d046e6e136d"])), "85958a923098822d8e1d34f1dbc56513");
        assert_eq!(hex(uuid("file", &[b"2df2d8c79f0d2fef"])), "df80515781b08ecf855fcc1a6e902c4e");
        assert_eq!(hex(uuid("clip", &[b"2df2d8c79f0d2fef", &[0], b"10440"])), "837ba3f20dd786da9bafcbd77d81a110");
    }
}
