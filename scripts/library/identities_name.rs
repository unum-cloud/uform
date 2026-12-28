//! What names a row: 16 bytes made from its content, equal wherever the content is.
//!
//! A name is `uuid(kind, bytes)`, whose kind and bytes depend on the columns of the shard alone:
//!
//!     Row                    item                          source
//!     Picture                file, its hash                the same
//!     Part of a film         clip, film's hash, 0, start   file, film's hash
//!     Whole film             as a part that starts at 0    file, its hash
//!     Whole film, `film`     as a part that starts at 0    film, its text
//!     Recording              file, its bytes               the same
//!     Text                   text, its bytes               the same
//!     Translation            text, its bytes               text, the original's
//!
//! A hash is the 16 hexadecimal digits of the xxh64 of the original file, which `key` holds once
//! the picture is in a `.tar` or the film is cut. The start is in decimal milliseconds, the zero is
//! one byte, and several texts are joined by zero bytes.
//!
//! File: scripts/library/identities_name.rs
//! Author: Ash Vardanian
//! Date: December 27, 2026

use std::fmt::{self, Write};

use anyhow::{Context, Result, bail, ensure};
use arrow::array::{Array, ArrayRef, AsArray, RecordBatch, StringArray};
use arrow::buffer::OffsetBuffer;
use arrow::compute::cast;
use arrow::datatypes::{DataType, Float64Type, Schema};
use stringzilla::Sha256;
use xxhash_rust::xxh64::xxh64;

pub type Uuid = [u8; 16];

/// The passage that a translated row was made from. It names the row's source, and is not kept.
pub const ORIGINAL: &str = "source_positive";

/// Names the film that a clip was cut from, where a builder knows no hash of it.
const FILM: &str = "film";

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

/// The columns that hold a whole file, one kind to a shard.
const PICTURES: [&str; 4] = ["jpg", "jpeg", "png", "webp"];
const FILMS: [&str; 3] = ["mp4", "webm", "mkv"];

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
    /// A picture in the row itself, in the named column.
    PictureFile(String),
    /// A part of a film, by its start to the nearest millisecond, halves up.
    Clip,
    /// A film in the row itself, in the named column, and what it was cut from, if a column says.
    Film(String, Option<&'static str>),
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
            Kind::PictureFile(column) => write!(out, "picture {column}"),
            Kind::Clip => write!(out, "clip"),
            Kind::Film(column, _) => write!(out, "film {column}"),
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
        let held = |names: &[&str]| names.iter().find(|name| has(name)).map(|name| name.to_string());
        if let Some(column) = held(&FILMS) {
            return Ok(Kind::Film(column, has(FILM).then_some(FILM)));
        }
        if let Some(column) = held(&PICTURES) {
            return Ok(Kind::PictureFile(column));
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
            Kind::PictureFile(column) => vec![column],
            Kind::Clip => vec!["key", "start_time"],
            Kind::Film(column, film) => [column.as_str()].into_iter().chain(*film).collect(),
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
            Kind::PictureFile(name) => {
                let hashes = file_hashes(column(name)?)?;
                for row in 0..batch.num_rows() {
                    let file = uuid("file", &[hashes.value(row).as_bytes()]);
                    names.items.push(file);
                    names.sources.push(file);
                }
            }
            Kind::Film(name, film) => {
                let films = film.map(|film| texts(column(film)?)).transpose()?;
                let hashes = file_hashes(column(name)?)?;
                for row in 0..batch.num_rows() {
                    let hash = hashes.value(row).as_bytes();
                    names.items.push(uuid("clip", &[hash, &[0], b"0"]));
                    names.sources.push(match &films {
                        Some(films) => {
                            ensure!(films.is_valid(row), "row {row} has no {FILM}");
                            uuid("film", &[texts_value(films, row)])
                        }
                        None => uuid("file", &[hash]),
                    });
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
pub fn name_texts(column: &ArrayRef) -> Result<Vec<Uuid>> {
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

/// What `key` holds of each file once it leaves its row.
fn file_hashes(files: &ArrayRef) -> Result<StringArray> {
    let files = cast(files, &DataType::LargeBinary)?;
    let mut digits = String::with_capacity(files.len() * 16);
    for (row, file) in files.as_binary::<i64>().iter().enumerate() {
        let file = file.filter(|file| !file.is_empty()).with_context(|| format!("row {row} has no file"))?;
        // xxHash, since `key` must repeat the digits already stored for every picture and clip.
        write!(digits, "{:016x}", xxh64(file, 0))?;
    }
    Ok(StringArray::new(OffsetBuffer::from_repeated_length(16, files.len()), digits.into_bytes().into(), None))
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
    use std::sync::Arc;

    use arrow::array::{BinaryArray, Float64Array};

    use super::*;

    fn name_one(columns: Vec<(&str, ArrayRef)>) -> (Uuid, Uuid) {
        let batch = RecordBatch::try_from_iter(columns).unwrap();
        let mut names = Names::default();
        Kind::of(&batch.schema(), None).unwrap().name(&batch, &mut names).unwrap();
        (names.items[0], names.sources[0])
    }

    #[test]
    fn a_file_in_its_row_is_named_as_the_copy_that_left_it() {
        let text = |value: &str| Arc::new(StringArray::from(vec![value])) as ArrayRef;
        let bytes = || Arc::new(BinaryArray::from(vec![&b"abc"[..]])) as ArrayRef;
        // The xxh64 of "abc"
        let key = || ("key", text("44bc2cf5ad770999"));
        let zero = || Arc::new(Float64Array::from(vec![0.0])) as ArrayRef;

        let picture = name_one(vec![("jpg", bytes()), ("key", text("000000001"))]);
        assert_eq!(picture, name_one(vec![key(), ("tar_byte_offset", zero())]));

        let film = name_one(vec![("mp4", bytes()), ("key", text("12345@N00_1"))]);
        assert_eq!(film, name_one(vec![("mp4", bytes()), ("start_time", zero()), key()]));

        // As MSR-VTT ships: the start is where another site shows the film
        let start = Arc::new(Float64Array::from(vec![137.72])) as ArrayRef;
        let shipped = name_one(vec![("mp4", bytes()), ("video_id", text("video0")), ("start_time", start)]);
        assert_eq!(shipped, film);

        let part = name_one(vec![("mp4", bytes()), ("film", text("q1"))]);
        assert_eq!(part, (film.0, uuid("film", &[b"q1"])));
    }

    #[test]
    fn a_row_without_a_file_is_refused_by_its_number() {
        let hash = |files: Vec<&[u8]>| file_hashes(&(Arc::new(BinaryArray::from(files)) as ArrayRef));
        assert_eq!(hash(vec![b"a", b"abc"]).unwrap().value(1), "44bc2cf5ad770999");
        assert_eq!(hash(vec![b"abc", b""]).unwrap_err().to_string(), "row 1 has no file");
    }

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
