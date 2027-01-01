//! What names a row: 16 bytes made from its content, equal wherever the content is, and how the
//! lists recognize it, by key and by fingerprint.
//!
//! A name is `uuid(kind, bytes)`, whose kind and bytes depend on the columns of the shard alone:
//!
//! ```text
//! Row                    item                            source
//! Picture                file, its digest                the same
//! Part of a film         clip, film's digest, 0, start   file, film's digest
//! Whole film             as a part that starts at 0      file, its digest
//! Whole film, film       as a part that starts at 0      film, its text
//! Recording              file, its bytes                 the same
//! Text                   text, its bytes                 the same
//! Translation            text, its bytes                 text, the original's
//! ```
//!
//! A digest is the 32 bytes of the SHA-256 of the original file, before any re-encoding. The start
//! is in decimal milliseconds, the zero is one byte, and several texts are joined by zero bytes.
//! The packers name the pictures of a `.tar` and the parts of a film as they pack them, so a packed
//! shard without names is refused here, and a row keeps the names it has. `key` holds the SHA-256
//! of the file as stored, and its 64 lowercase hexadecimal digits, a dot and the old extension name
//! its member in a `.tar`.
//!
//! File: scripts/library/row_keys_and_fingerprints.rs
//! Author: Ash Vardanian
//! Date: December 27, 2026

use std::collections::HashMap;
use std::fmt::{self, Display, Write};
use std::fs::File;
use std::io::{self, BufWriter, Stdout};
use std::path::Path;

use anyhow::{Context, Result, bail, ensure};
use arrow::array::{Array, ArrayRef, AsArray, BooleanArray, RecordBatch};
use arrow::compute::cast;
use arrow::datatypes::{DataType, Float64Type, Schema};
use arrow::util::display::array_value_to_string;
use parquet::arrow::ProjectionMask;
use parquet::arrow::arrow_reader::{ParquetRecordBatchReaderBuilder, RowSelection};
use parquet::file::reader::ChunkReader;
use parquet::schema::types::SchemaDescriptor;
use stringzilla as sz;
use unicode_properties::{GeneralCategory, GeneralCategoryGroup, UnicodeGeneralCategory};

use crate::library::parquet_and_tar_shards::write_hex;
use crate::library::text_columns_and_folding::TextRows;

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

/// The columns that name a row.
pub const NAME_COLUMNS: [&str; 2] = ["item", "source"];
/// The columns that hold a whole file, one kind to a shard.
pub const PICTURES: [&str; 4] = ["jpg", "jpeg", "png", "webp"];
pub const FILMS: [&str; 3] = ["mp4", "webm", "mkv"];

/// Lanes that StringZilla's multi-state SHA-256 advances in one call on AVX-512.
const SHA256_LANES: usize = 16;
/// Live lanes below which one stream each is faster, as StringZilla-CLI measured: a call costs the
/// same for one lane as for sixteen.
const LANES_WORTH_A_GROUP: usize = 9;

/// Appends the SHA-256 of each message to `digests`, in their order. Messages are hashed
/// `SHA256_LANES` at a time in order of length, so that the lanes of a call end together.
pub fn sha256_many(messages: &[&[u8]], digests: &mut Vec<sz::SHA256Digest>) -> Result<()> {
    let start = digests.len();
    digests.resize(start + messages.len(), [0; 32]);
    let digests = &mut digests[start..];
    let mut order: Vec<usize> = (0..messages.len()).collect();
    order.sort_unstable_by_key(|&at| std::cmp::Reverse(messages[at].len()));
    for group in order.chunks(SHA256_LANES) {
        if group.len() < LANES_WORTH_A_GROUP {
            group.iter().for_each(|&at| digests[at] = sz::SHA256::hash(messages[at]));
            continue;
        }
        let (mut states, mut hashed) = ([sz::SHA256::new(); SHA256_LANES], [[0; 32]; SHA256_LANES]);
        let mut lanes: [&[u8]; SHA256_LANES] = [&[]; SHA256_LANES];
        group.iter().zip(&mut lanes).for_each(|(&at, lane)| *lane = messages[at]);
        sz::sha256_multistate_update(&mut states[..group.len()], &lanes[..group.len()])?;
        sz::sha256_multistate_digest(&states[..group.len()], &mut hashed[..group.len()])?;
        group.iter().zip(hashed).for_each(|(&at, digest)| digests[at] = digest);
    }
    Ok(())
}

/// The file of every row of a binary column, refusing a row without one.
fn files(column: &ArrayRef) -> Result<Vec<&[u8]>> {
    let files: Vec<Option<&[u8]>> = match column.data_type() {
        DataType::Binary => column.as_binary::<i32>().iter().collect(),
        DataType::LargeBinary => column.as_binary::<i64>().iter().collect(),
        DataType::BinaryView => column.as_binary_view().iter().collect(),
        kind => bail!("a file column of {kind}"),
    };
    let files = files.into_iter().enumerate();
    files
        .map(|(row, file)| file.filter(|file| !file.is_empty()).with_context(|| format!("row {row} has no file")))
        .collect()
}

/// A version 8 UUID of the SHA-256 of the kind, a zero byte and the name.
pub fn uuid(kind: &str, name: &[&[u8]]) -> Uuid {
    let mut state = sz::SHA256::new();
    state.update(kind.as_bytes()).update(&[0]);
    for part in name {
        state.update(part);
    }
    uuid_of(&state.digest())
}

/// The version 8 UUID of a digest: its first 16 bytes, with the version and the variant set.
fn uuid_of(digest: &sz::SHA256Digest) -> Uuid {
    let mut uuid: Uuid = digest[..16].try_into().unwrap();
    uuid[6] = uuid[6] & 0x0F | 0x80;
    uuid[8] = uuid[8] & 0x3F | 0x80;
    uuid
}

/// Whether a packer wrote the shard: its pictures lie in a `.tar`, or its clips were cut from the
/// film that `key` names.
pub fn is_packed(schema: &Schema) -> bool {
    let has = |name: &str| schema.column_with_name(name).is_some();
    has("tar_byte_offset") || has("mp4") && has("key") && has("start_time")
}

/// What the rows of a shard are, and so what names them.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum RowKind {
    /// A picture in the row itself, in the named column.
    PictureFile(String),
    /// A film in the row itself, in the named column, and what it was cut from, if a column says.
    Film(String, Option<&'static str>),
    Recording,
    /// A passage, a function or a sentence, in the named column.
    Text(String),
    /// A translated passage beside the one it was made from.
    Translation,
}

impl fmt::Display for RowKind {
    fn fmt(&self, out: &mut fmt::Formatter) -> fmt::Result {
        match self {
            RowKind::PictureFile(column) => write!(out, "picture {column}"),
            RowKind::Film(column, _) => write!(out, "film {column}"),
            RowKind::Recording => write!(out, "recording"),
            RowKind::Text(column) => write!(out, "text {column}"),
            RowKind::Translation => write!(out, "translation"),
        }
    }
}

/// The items and the sources of a shard's rows.
#[derive(Default)]
pub struct Names {
    pub items: Vec<Uuid>,
    pub sources: Vec<Uuid>,
}

impl RowKind {
    pub fn of(schema: &Schema, text: Option<&str>) -> Result<Self> {
        let has = |name: &str| schema.column_with_name(name).is_some();
        ensure!(!is_packed(schema), "a packed shard names its rows when it is packed");
        if let Some(column) = text {
            ensure!(has(column), "no column {column}");
            return Ok(RowKind::Text(column.into()));
        }
        let held = |names: &[&str]| names.iter().find(|name| has(name)).map(|name| name.to_string());
        if let Some(column) = held(&FILMS) {
            return Ok(RowKind::Film(column, has(FILM).then_some(FILM)));
        }
        if let Some(column) = held(&PICTURES) {
            return Ok(RowKind::PictureFile(column));
        }
        if has("audio") {
            return Ok(RowKind::Recording);
        }
        if has("positive") && has(ORIGINAL) {
            return Ok(RowKind::Translation);
        }
        let column = POSITIVES.into_iter().find(|name| has(name)).context("no column to name its rows by")?;
        Ok(RowKind::Text(column.into()))
    }

    pub fn columns(&self) -> Vec<&str> {
        match self {
            RowKind::PictureFile(column) => vec![column],
            RowKind::Film(column, film) => [column.as_str()].into_iter().chain(*film).collect(),
            RowKind::Recording => vec!["audio"],
            RowKind::Text(column) => vec![column],
            RowKind::Translation => vec!["positive", ORIGINAL],
        }
    }

    /// Names the rows of a batch that holds at least the kind's columns.
    pub fn name(&self, batch: &RecordBatch, names: &mut Names) -> Result<()> {
        let column = |name: &str| batch.column_by_name(name).with_context(|| format!("no column {name}"));
        match self {
            RowKind::PictureFile(name) => {
                let mut digests = Vec::new();
                sha256_many(&files(column(name)?)?, &mut digests)?;
                for digest in &digests {
                    let item = uuid("file", &[digest]);
                    names.items.push(item);
                    names.sources.push(item);
                }
            }
            RowKind::Film(name, film) => {
                let films = film.map(|film| large_texts(column(film)?)).transpose()?;
                let films = films.as_ref().map(|films| films.as_string::<i64>());
                let mut digests = Vec::new();
                sha256_many(&files(column(name)?)?, &mut digests)?;
                for (row, digest) in digests.iter().enumerate() {
                    names.items.push(uuid("clip", &[digest, &[0], b"0"]));
                    names.sources.push(match films {
                        Some(films) => {
                            ensure!(films.is_valid(row), "row {row} has no {FILM}");
                            uuid("film", &[films.value(row).as_bytes()])
                        }
                        None => uuid("file", &[digest]),
                    });
                }
            }
            RowKind::Recording => {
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
            RowKind::Text(name) => {
                let start = names.items.len();
                name_texts(column(name)?, &mut names.items).with_context(|| format!("in {name}"))?;
                names.sources.extend_from_slice(&names.items[start..]);
            }
            RowKind::Translation => {
                name_texts(column("positive")?, &mut names.items)?;
                name_texts(column(ORIGINAL)?, &mut names.sources)?;
            }
        }
        Ok(())
    }
}

/// Appends the name of each row to `names`: its text, or all of its texts where it has a list.
/// A null string inside a list is named as an empty one.
pub fn name_texts(column: &ArrayRef, names: &mut Vec<Uuid>) -> Result<()> {
    let cast;
    let column = match column.data_type() {
        DataType::Dictionary(..) => {
            cast = large_texts(column)?;
            &cast
        }
        _ => column,
    };
    let rows = TextRows::new(column)?;
    for row in 0..column.len() {
        ensure!(column.is_valid(row), "row {row} has no text");
        let (strings, places) = rows.places(row);
        let mut state = sz::SHA256::new();
        state.update(b"text").update(&[0]);
        for (order, at) in places.enumerate() {
            if order > 0 {
                state.update(&[0]);
            }
            state.update(strings.bytes(at));
        }
        names.push(uuid_of(&state.digest()));
    }
    Ok(())
}

fn large_texts(column: &ArrayRef) -> Result<ArrayRef> {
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

/// How the lists recognize a row: by its key and by its fingerprint.
pub struct RowFingerprint {
    pub key: String,
    pub fingerprint: String,
}

fn holds_binary(kind: &DataType) -> bool {
    match kind {
        DataType::Struct(fields) => fields.iter().any(|field| holds_binary(field.data_type())),
        DataType::List(field) | DataType::LargeList(field) => holds_binary(field.data_type()),
        kind => kind.is_binary(),
    }
}

/// The columns that a fingerprint covers, and `key`, which names the row besides even where it is
/// binary.
pub fn printed_columns(schema: &Schema, parquet: &SchemaDescriptor) -> ProjectionMask {
    let roots = (0..schema.fields().len()).filter(|&at| !holds_binary(schema.field(at).data_type()));
    ProjectionMask::roots(parquet, roots.chain(schema.index_of("key").ok()))
}

/// The string as Python's `repr` prints it.
fn write_text(text: &str, out: &mut String) {
    let quote = if text.contains('\'') && !text.contains('"') { '"' } else { '\'' };
    out.push(quote);
    for character in text.chars() {
        let is_hidden = match character.general_category_group() {
            GeneralCategoryGroup::Other => true,
            GeneralCategoryGroup::Separator => {
                character.general_category() != GeneralCategory::SpaceSeparator || character != ' '
            }
            _ => false,
        };
        match character {
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\\' => out.push_str("\\\\"),
            _ if character == quote => out.extend(['\\', quote]),
            _ if !is_hidden => out.push(character),
            '\0'..='\u{ff}' => write!(out, "\\x{:02x}", u32::from(character)).unwrap(),
            '\u{100}'..='\u{ffff}' => write!(out, "\\u{:04x}", u32::from(character)).unwrap(),
            _ => write!(out, "\\U{:08x}", u32::from(character)).unwrap(),
        }
    }
    out.push(quote);
}

/// The number as Python's `repr` prints it: the fewest digits that name it, and the even one of two
/// that are as near.
fn write_float(value: f64, out: &mut String) {
    if !value.is_finite() {
        out.push_str(&value.to_string().to_lowercase());
        return;
    }
    // The shortest form rounds a tie up, and the form of a given length rounds it to even.
    let shortest = format!("{value:e}");
    let (digits, exponent) = shortest.split_once('e').unwrap();
    let (decimals, exponent) =
        (digits.trim_start_matches('-').len().saturating_sub(2), exponent.parse::<i32>().unwrap());
    let rounded = format!("{value:.decimals$e}");
    let is_same = rounded.parse() == Ok(value);
    if value != 0.0 && !(-4..16).contains(&exponent) {
        let digits = if is_same { rounded.split_once('e').unwrap().0 } else { digits };
        write!(out, "{digits}e{exponent:+03}").unwrap();
    } else if is_same {
        write!(out, "{value:.*}", (decimals as i32 - exponent).max(1) as usize).unwrap();
    } else {
        write!(out, "{value:?}").unwrap();
    }
}

/// The value as Python's `repr` prints it.
fn write_value(array: &dyn Array, row: usize, out: &mut String) -> Result<()> {
    if array.is_null(row) {
        out.push_str("None");
        return Ok(());
    }
    match array.data_type() {
        DataType::Utf8 | DataType::LargeUtf8 | DataType::Utf8View | DataType::Dictionary(..) => {
            write_text(&array_value_to_string(array, row)?, out)
        }
        kind if kind.is_integer() => out.push_str(&array_value_to_string(array, row)?),
        kind if kind.is_floating() => {
            let value = cast(&array.slice(row, 1), &DataType::Float64)?.as_primitive::<Float64Type>().value(0);
            write_float(value, out);
        }
        DataType::Boolean => {
            let value = array.as_any().downcast_ref::<BooleanArray>().unwrap().value(row);
            out.push_str(if value { "True" } else { "False" });
        }
        DataType::List(_) | DataType::LargeList(_) => {
            let values = match array.as_list_opt::<i32>() {
                Some(lists) => lists.value(row),
                None => array.as_list::<i64>().value(row),
            };
            out.push('[');
            for at in 0..values.len() {
                out.push_str(if at == 0 { "" } else { ", " });
                write_value(&values, at, out)?;
            }
            out.push(']');
        }
        DataType::Struct(fields) => {
            out.push('{');
            for (order, (field, values)) in fields.iter().zip(array.as_struct().columns()).enumerate() {
                out.push_str(if order == 0 { "" } else { ", " });
                write_text(field.name(), out);
                out.push_str(": ");
                write_value(values, row, out)?;
            }
            out.push('}');
        }
        kind => bail!("no fingerprint for a column of {kind}"),
    }
    Ok(())
}

/// The keys and fingerprints of the given rows, in order, of the shard.
///
/// The fingerprint is the start of the SHA-256 of what Python prints for `sorted(row.items())`
/// without binary columns, so it equals the ones in the lists made before.
pub fn fingerprint_rows(path: &Path, rows: &[usize]) -> Result<HashMap<usize, RowFingerprint>> {
    fingerprint_rows_of(ParquetRecordBatchReaderBuilder::try_new(File::open(path)?)?, rows)
}

/// The same for an open shard. It reads the `printed_columns` of the row groups that hold a row.
pub fn fingerprint_rows_of<T: ChunkReader + 'static>(
    builder: ParquetRecordBatchReaderBuilder<T>,
    rows: &[usize],
) -> Result<HashMap<usize, RowFingerprint>> {
    let schema = builder.schema().clone();
    let mask = printed_columns(&schema, builder.parquet_schema());
    let (mut groups, mut ranges, mut start, mut before) = (Vec::new(), Vec::new(), 0, 0);
    for (group, metadata) in builder.metadata().row_groups().iter().enumerate() {
        let end = start + usize::try_from(metadata.num_rows())?;
        let here = rows.partition_point(|&row| row < start)..rows.partition_point(|&row| row < end);
        if !here.is_empty() {
            groups.push(group);
            ranges.extend(rows[here].iter().map(|row| row - start + before).map(|at| at..at + 1));
            before += end - start;
        }
        start = end;
    }
    let selection = RowSelection::from_consecutive_ranges(ranges.into_iter(), before);
    let mut names = HashMap::with_capacity(rows.len());
    let mut places = rows.iter();
    let (mut printed, mut ends, mut digests) = (String::new(), Vec::new(), Vec::new());
    for batch in builder.with_projection(mask).with_row_groups(groups).with_row_selection(selection).build()? {
        let batch = batch?;
        let schema = batch.schema();
        let fields = schema.fields().iter().zip(batch.columns());
        let fields = fields.filter(|(field, _)| !holds_binary(field.data_type()));
        let mut columns: Vec<_> = fields.map(|(field, column)| (field.name(), column)).collect();
        columns.sort_by_key(|(name, _)| *name);
        printed.clear();
        ends.clear();
        for at in 0..batch.num_rows() {
            printed.push('[');
            for (order, (name, column)) in columns.iter().enumerate() {
                printed.push_str(if order == 0 { "(" } else { ", (" });
                write_text(name, &mut printed);
                printed.push_str(", ");
                write_value(column, at, &mut printed)?;
                printed.push(')');
            }
            printed.push(']');
            ends.push(printed.len());
        }
        let starts = std::iter::once(0).chain(ends.iter().copied());
        let rows: Vec<&[u8]> = starts.zip(&ends).map(|(start, &end)| &printed.as_bytes()[start..end]).collect();
        digests.clear();
        sha256_many(&rows, &mut digests)?;
        for (at, digest) in digests.iter().enumerate() {
            let row = *places.next().unwrap();
            let mut fingerprint = [0; 16];
            write_hex(&digest[..8], &mut fingerprint);
            let fingerprint = std::str::from_utf8(&fingerprint)?.into();
            let key = match batch.column_by_name("key") {
                Some(keys) if keys.is_valid(at) => array_value_to_string(keys, at)?,
                _ => String::new(),
            };
            names.insert(
                row,
                RowFingerprint { key: if key.is_empty() { format!("row {row}") } else { key }, fingerprint },
            );
        }
    }
    Ok(names)
}

/// How a row's key is stored: as text, such as the 16 digits of an old hash or a URL, or as the 32
/// bytes of a SHA-256.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum KeyForm {
    Text,
    Digest,
}

/// A row's key as it is stored, equal to another only in the same form and bytes.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Key<'keys> {
    pub form: KeyForm,
    pub bytes: &'keys [u8],
}

impl Key<'_> {
    pub fn owned(&self) -> (KeyForm, Vec<u8>) {
        (self.form, self.bytes.to_vec())
    }
}

/// As the lists write it: text as it is, and a digest in lowercase hexadecimal digits.
impl fmt::Display for Key<'_> {
    fn fmt(&self, out: &mut fmt::Formatter) -> fmt::Result {
        match self.form {
            KeyForm::Text => out.write_str(&String::from_utf8_lossy(self.bytes)),
            KeyForm::Digest => self.bytes.iter().try_for_each(|byte| write!(out, "{byte:02x}")),
        }
    }
}

/// Where a row's key ends in the buffer of `Keys`, and its form.
#[derive(Clone, Copy)]
struct KeyEnd {
    end: usize,
    form: KeyForm,
}

/// The keys of many rows in one buffer.
#[derive(Default)]
pub struct Keys {
    bytes: Vec<u8>,
    ends: Vec<KeyEnd>,
}

impl Keys {
    /// The `key` of every row of the shard.
    pub fn read(path: &Path) -> Result<Self> {
        let builder = ParquetRecordBatchReaderBuilder::try_new(File::open(path)?)?;
        builder.schema().index_of("key").context("no column key")?;
        let mask = ProjectionMask::columns(builder.parquet_schema(), ["key"]);
        let mut keys = Self::default();
        for batch in builder.with_projection(mask).build()? {
            keys.extend(batch?.column_by_name("key").context("no column key")?)?;
        }
        Ok(keys)
    }

    /// Appends the keys of a column of text or of 32-byte digests, refusing a row without one.
    pub fn extend(&mut self, column: &dyn Array) -> Result<()> {
        ensure!(column.null_count() == 0, "a row has no key");
        let mut texts = |text: &str| self.push(KeyForm::Text, text.as_bytes());
        match column.data_type() {
            DataType::Utf8 => column.as_string::<i32>().iter().flatten().for_each(&mut texts),
            DataType::LargeUtf8 => column.as_string::<i64>().iter().flatten().for_each(&mut texts),
            DataType::Utf8View => column.as_string_view().iter().flatten().for_each(&mut texts),
            DataType::FixedSizeBinary(32) => {
                let digests = column.as_fixed_size_binary();
                digests.iter().flatten().for_each(|digest| self.push(KeyForm::Digest, digest));
            }
            kind => bail!("a key of {kind}"),
        }
        Ok(())
    }

    pub fn push(&mut self, form: KeyForm, bytes: &[u8]) {
        self.bytes.extend_from_slice(bytes);
        self.ends.push(KeyEnd { end: self.bytes.len(), form });
    }

    pub fn len(&self) -> usize {
        self.ends.len()
    }

    pub fn is_empty(&self) -> bool {
        self.ends.is_empty()
    }

    pub fn get(&self, row: usize) -> Key<'_> {
        let start = row.checked_sub(1).map_or(0, |before| self.ends[before].end);
        let KeyEnd { end, form } = self.ends[row];
        Key { form, bytes: &self.bytes[start..end] }
    }

    pub fn iter(&self) -> impl Iterator<Item = Key<'_>> {
        (0..self.len()).map(|row| self.get(row))
    }
}

/// Tab-separated lines with a field for each column, on the screen, in a file or in a buffer of one
/// worker. Each line reaches the output in one write, so lines of several tables never mix.
pub struct Table<Output, const COLUMNS: usize> {
    output: Output,
    line: String,
}

impl<const COLUMNS: usize> Table<Stdout, COLUMNS> {
    pub fn print(columns: [&str; COLUMNS]) -> Result<Self> {
        Self::headed(io::stdout(), columns)
    }
}

impl<const COLUMNS: usize> Table<BufWriter<File>, COLUMNS> {
    pub fn create(path: &Path, columns: [&str; COLUMNS]) -> Result<Self> {
        let file = File::create(path).with_context(|| path.display().to_string())?;
        Self::headed(BufWriter::new(file), columns)
    }
}

impl<Output: io::Write, const COLUMNS: usize> Table<Output, COLUMNS> {
    pub fn headed(output: Output, columns: [&str; COLUMNS]) -> Result<Self> {
        let mut table = Self::headless(output);
        table.row(columns.each_ref().map(|column| column as _))?;
        Ok(table)
    }

    pub fn headless(output: Output) -> Self {
        Self { output, line: String::new() }
    }

    /// Quotes a field only where a tab, a quote or a line break needs it.
    pub fn row(&mut self, fields: [&dyn Display; COLUMNS]) -> Result<()> {
        self.line.clear();
        for (at, field) in fields.into_iter().enumerate() {
            self.line.push_str(if at == 0 { "" } else { "\t" });
            let start = self.line.len();
            write!(self.line, "{field}")?;
            if self.line[start..].contains(['\t', '"', '\n', '\r']) {
                let quoted = self.line[start..].replace('"', "\"\"");
                self.line.truncate(start);
                self.line.extend(["\"", &quoted, "\""]);
            }
        }
        self.line.push('\n');
        Ok(self.output.write_all(self.line.as_bytes())?)
    }

    pub fn output(&mut self) -> &mut Output {
        &mut self.output
    }

    /// Writes what is buffered, which a drop would do without telling of an error.
    pub fn finish(mut self) -> Result<Output> {
        self.output.flush()?;
        Ok(self.output)
    }
}

/// Quoted as the lists made before are: only where a tab, a quote or a line break needs it.
pub fn write_line(fields: &[&str], out: &mut String) {
    for (at, field) in fields.iter().enumerate() {
        out.push_str(if at == 0 { "" } else { "\t" });
        if field.contains(['\t', '"', '\n', '\r']) {
            out.extend(["\"", &field.replace('"', "\"\""), "\""]);
        } else {
            out.push_str(field);
        }
    }
    out.push('\n');
}

/// The bytes that twice as many lowercase or uppercase hexadecimal digits spell.
pub fn read_hex<const BYTES: usize>(digits: &str) -> Result<[u8; BYTES]> {
    let is_hex = digits.len() == 2 * BYTES && digits.bytes().all(|digit| digit.is_ascii_hexdigit());
    ensure!(is_hex, "{digits:?} is not {} hexadecimal digits", 2 * BYTES);
    let mut bytes = [0; BYTES];
    for (byte, pair) in bytes.iter_mut().zip(digits.as_bytes().as_chunks::<2>().0) {
        *byte = u8::from_str_radix(std::str::from_utf8(pair)?, 16)?;
    }
    Ok(bytes)
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use arrow::array::{BinaryArray, Float64Array, ListBuilder, StringArray, StringBuilder};
    use arrow::datatypes::Field;

    use super::*;

    fn name_one(columns: Vec<(&str, ArrayRef)>) -> (Uuid, Uuid) {
        let batch = RecordBatch::try_from_iter(columns).unwrap();
        let mut names = Names::default();
        RowKind::of(&batch.schema(), None).unwrap().name(&batch, &mut names).unwrap();
        (names.items[0], names.sources[0])
    }

    #[test]
    fn a_table_quotes_only_what_a_reader_would_split() {
        let mut table = Table::headed(Vec::new(), ["shard", "text"]).unwrap();
        table.row([&"a/all-00000", &"plain, as it is"]).unwrap();
        table.row([&7, &"says \"no\"\tand\nleaves"]).unwrap();
        let lines = table.finish().unwrap();
        let expected = "shard\ttext\na/all-00000\tplain, as it is\n7\t\"says \"\"no\"\"\tand\nleaves\"\n";
        assert_eq!(std::str::from_utf8(&lines).unwrap(), expected);
        let mut reader = csv::ReaderBuilder::new().delimiter(b'\t').from_reader(&lines[..]);
        assert_eq!(&reader.records().nth(1).unwrap().unwrap()[1], "says \"no\"\tand\nleaves");
    }

    #[test]
    fn a_file_in_its_row_is_named_by_its_digest() {
        let file = || Arc::new(BinaryArray::from(vec![&b"abc"[..]])) as ArrayRef;
        let (picture, _) = name_one(vec![("jpg", file())]);
        assert_eq!(hex(picture), "1483b92dca428aa089b2dca87e9aaf83");

        // As MSR-VTT ships: the start is where another site shows the film
        let start = Arc::new(Float64Array::from(vec![137.72])) as ArrayRef;
        let film = Arc::new(StringArray::from(vec!["q1"])) as ArrayRef;
        let (clip, source) = name_one(vec![("mp4", file()), ("start_time", start), ("film", film)]);
        assert_eq!(
            (hex(clip), hex(source)),
            ("2217ef02393a85a98f4ad884d956625a".into(), "a76f74cbfba889719a755db7959373c4".into())
        );

        let empty =
            RecordBatch::try_from_iter([("jpg", Arc::new(BinaryArray::from(vec![&b""[..]])) as ArrayRef)]).unwrap();
        let error = RowKind::PictureFile("jpg".into()).name(&empty, &mut Names::default()).unwrap_err();
        assert_eq!(error.to_string(), "row 0 has no file");
    }

    #[test]
    fn a_packed_shard_is_refused_even_by_its_text() {
        let offsets = Arc::new(Float64Array::from(vec![0.0])) as ArrayRef;
        let caption = Arc::new(StringArray::from(vec!["a cat"])) as ArrayRef;
        let packed = RecordBatch::try_from_iter([("tar_byte_offset", offsets), ("caption", caption)]).unwrap();
        assert!(RowKind::of(&packed.schema(), None).is_err());
        assert!(RowKind::of(&packed.schema(), Some("caption")).is_err());
    }

    #[test]
    fn a_list_of_texts_is_named_as_its_parts_joined_by_zero_bytes() {
        let parts: [&[u8]; 3] = [b"one", b"", b"three"];
        let mut lists = ListBuilder::new(StringBuilder::new());
        lists.append_value(["one", "", "three"].map(Some));
        lists.append_value([Some("one")]);
        let mut names = Vec::new();
        let narrow = Arc::new(lists.finish()) as ArrayRef;
        name_texts(&narrow, &mut names).unwrap();
        assert_eq!(names, [uuid("text", &[&parts.join(&0u8)]), uuid("text", &[b"one"])]);
        let wide =
            arrow::compute::cast(&narrow, &DataType::LargeList(Arc::new(Field::new("item", DataType::Utf8, true))));
        name_texts(&wide.unwrap(), &mut names).unwrap();
        assert_eq!(names[..2], names[2..]);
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

    #[test]
    fn many_messages_hash_as_each_alone() {
        let lengths =
            [0, 1, 55, 56, 64, 1000, 3 << 20, 17, 0, 4096, (1 << 20) + 1, 9, 100_000, 2, 63, 65, 128, 33, 5000];
        let messages: Vec<Vec<u8>> =
            lengths.iter().map(|&length| (0..length).map(|at| (at * 31 % 251) as u8).collect()).collect();
        let messages: Vec<&[u8]> = messages.iter().map(Vec::as_slice).collect();
        let mut digests = vec![[7; 32]];
        sha256_many(&messages, &mut digests).unwrap();
        assert_eq!(digests[0], [7; 32]);
        assert!(messages.iter().zip(&digests[1..]).all(|(message, digest)| *digest == sz::SHA256::hash(message)));
        sha256_many(&messages[..5], &mut digests).unwrap();
        assert!(
            messages[..5]
                .iter()
                .zip(&digests[lengths.len() + 1..])
                .all(|(message, digest)| *digest == sz::SHA256::hash(message))
        );
    }

    #[test]
    fn a_file_named_by_its_old_digits_keeps_a_name_apart_from_its_digest() {
        // `abc` as its xxh64 digits named it before, and as its SHA-256 names it now.
        assert_eq!(hex(uuid("file", &[b"44bc2cf5ad770999"])), "ba8f55feca47872db2bf9ed72aa43e07");
        assert_eq!(hex(uuid("file", &[&sz::SHA256::hash(b"abc")])), "1483b92dca428aa089b2dca87e9aaf83");
    }

    #[test]
    fn numbers_print_as_in_python() {
        let mut out = String::new();
        // The second is as near to ...813.
        for value in
            [2.092123031616211e-5, 0.0013246536254882812, 0.0001, 1.0, 0.0, -3e-7, 1e16, 123456789012345.6, f64::NAN]
        {
            write_float(value, &mut out);
            out.push(' ');
        }
        for value in [f64::INFINITY, f64::NEG_INFINITY, -0.0] {
            write_float(value, &mut out);
            out.push(' ');
        }
        assert_eq!(
            out,
            "2.092123031616211e-05 0.0013246536254882812 0.0001 1.0 0.0 -3e-07 1e+16 123456789012345.6 nan inf -inf -0.0 "
        );
    }

    #[test]
    fn a_key_reads_alike_as_text_or_as_a_digest() {
        let digest = [0xab; 32];
        let batch = arrow::array::RecordBatch::try_from_iter([(
            "key",
            std::sync::Arc::new(arrow::array::FixedSizeBinaryArray::try_from_iter([digest].iter()).unwrap())
                as arrow::array::ArrayRef,
        )])
        .unwrap();
        let folder = tempfile::tempdir().unwrap();
        let path = folder.path().join("shard.parquet");
        let mut writer =
            parquet::arrow::ArrowWriter::try_new(File::create(&path).unwrap(), batch.schema(), None).unwrap();
        writer.write(&batch).unwrap();
        writer.close().unwrap();

        let mut keys = Keys::read(&path).unwrap();
        keys.extend(&arrow::array::StringArray::from(vec!["ab".repeat(32)])).unwrap();
        assert_eq!(keys.get(0), Key { form: KeyForm::Digest, bytes: &digest });
        assert_ne!(keys.get(0), keys.get(1));
        assert_eq!(keys.get(0).to_string(), keys.get(1).to_string());
        assert_eq!(fingerprint_rows(&path, &[0]).unwrap()[&0].key, keys.get(0).to_string());
        assert!(keys.extend(&arrow::array::StringArray::from(vec![None::<&str>])).is_err());
        let short = arrow::array::FixedSizeBinaryArray::try_from_iter([[0xab; 31]].iter()).unwrap();
        assert!(keys.extend(&short).is_err());
    }

    #[test]
    fn a_fingerprint_matches_the_one_a_list_recorded() {
        // Row 3777 of `mmarco/v2/train/ko-00000.parquet`, as `mmarco-ko-rows.tsv` lists it
        let texts = [
            ("query", "몇 개의 식민지가 헌법을 비준했습니까?"),
            ("positive", "미국 헌법을 비준한 최초의 13개 식민지"),
            (
                "negative",
                "제3조. 이 조항은 의회에서 각 주에 이 조항을 제출한 날로부터 7년 이내에 각 주의 의회에서 헌법 개정안으로 비준하지 않는 한 효력을 갖지 않는다.",
            ),
            ("source_query", "how many colonies ratified the constitution"),
            (
                "source_positive",
                "The 13 original colonies that ratified the Constitution of the United States of America",
            ),
        ];
        let columns = texts.map(|(name, text)| (name, Arc::new(StringArray::from(vec![text])) as ArrayRef));
        let batch = RecordBatch::try_from_iter(columns).unwrap();
        let folder = tempfile::tempdir().unwrap();
        let path = folder.path().join("shard.parquet");
        let mut writer =
            parquet::arrow::ArrowWriter::try_new(File::create(&path).unwrap(), batch.schema(), None).unwrap();
        writer.write(&batch).unwrap();
        writer.close().unwrap();
        assert_eq!(fingerprint_rows(&path, &[0]).unwrap()[&0].fingerprint, "ef7708e9112b21b8");
    }

    #[test]
    fn rows_fingerprinted_together_have_the_ones_they_have_alone() {
        let texts = (0..SHA256_LANES + 5).map(|row| Some("tide ".repeat(row * 7 % 40)));
        let texts: ArrayRef = Arc::new(StringArray::from_iter(texts));
        let batch = RecordBatch::try_from_iter([("text", texts)]).unwrap();
        let folder = tempfile::tempdir().unwrap();
        let path = folder.path().join("shard.parquet");
        let mut writer =
            parquet::arrow::ArrowWriter::try_new(File::create(&path).unwrap(), batch.schema(), None).unwrap();
        writer.write(&batch).unwrap();
        writer.close().unwrap();
        let rows: Vec<usize> = (0..batch.num_rows()).collect();
        let together = fingerprint_rows(&path, &rows).unwrap();
        assert_eq!(together.len(), rows.len());
        for row in rows {
            assert_eq!(together[&row].fingerprint, fingerprint_rows(&path, &[row]).unwrap()[&row].fingerprint);
        }
    }

    #[test]
    fn text_prints_as_in_python() {
        let mut out = String::new();
        write_text("it's \u{a0}กำ\u{200b}\n\\", &mut out);
        write_text("'\"", &mut out);
        assert_eq!(out, "\"it's \\xa0กำ\\u200b\\n\\\\\"'\\'\"'");
    }
}
