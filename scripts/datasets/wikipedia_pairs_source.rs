//! The main files of USearchWiki, read by column and row group from a folder or a bucket.
//!
//! File: scripts/datasets/wikipedia_pairs_source.rs
//! Author: Ash Vardanian
//! Date: December 27, 2026

use std::fs::File;
use std::os::unix::fs::FileExt;
use std::process::Command;
use std::time::Duration;

use arrow::array::{Array, AsArray, FixedSizeBinaryArray, RecordBatch, StringArray, StructArray};
use arrow::compute::concat_batches;
use arrow::datatypes::{UInt8Type, UInt16Type, UInt32Type};
use bytes::{Buf, Bytes};
use parquet::arrow::ProjectionMask;
use parquet::arrow::arrow_reader::{ArrowReaderMetadata, ParquetRecordBatchReaderBuilder};
use parquet::errors::{ParquetError, Result as ParquetResult};
use parquet::file::metadata::ParquetMetaDataReader;
use parquet::file::reader::{ChunkReader, Length};
use rayon::prelude::*;

use crate::Failure;
use crate::wikipedia_pairs_articles::Section;

enum Address {
    Local(File),
    Remote(String),
}

struct Stem {
    address: Address,
    size: u64,
    metadata: ArrowReaderMetadata,
}

pub struct Source {
    stems: Vec<Stem>,
    agent: ureq::Agent,
}

/// The ranges of a file that hold the columns of one row group.
struct Ranges {
    size: u64,
    pieces: Vec<(u64, Bytes)>,
}

impl Length for Ranges {
    fn len(&self) -> u64 {
        self.size
    }
}

impl ChunkReader for Ranges {
    type T = bytes::buf::Reader<Bytes>;

    fn get_read(&self, start: u64) -> ParquetResult<Self::T> {
        let holds = |(first, piece): &&(u64, Bytes)| (*first..*first + piece.len() as u64).contains(&start);
        let (first, piece) = self
            .pieces
            .iter()
            .find(holds)
            .ok_or_else(|| ParquetError::General(format!("byte {start} was not read")))?;
        Ok(piece.slice((start - first) as usize..).reader())
    }

    fn get_bytes(&self, start: u64, length: usize) -> ParquetResult<Bytes> {
        let rest = self.get_read(start)?.into_inner();
        if rest.len() < length {
            Err(ParquetError::EOF(format!("{length} bytes at {start}")))
        } else {
            Ok(rest.slice(..length))
        }
    }
}

impl Address {
    fn read(&self, agent: &ureq::Agent, first: u64, length: usize) -> Result<Bytes, Failure> {
        let mut bytes = Vec::with_capacity(length);
        let url = match self {
            Address::Local(file) => {
                bytes.resize(length, 0);
                file.read_exact_at(&mut bytes, first)?;
                return Ok(bytes.into());
            }
            Address::Remote(url) => url,
        };
        let mut wait = Duration::from_millis(500);
        loop {
            let range = format!("bytes={first}-{}", first + length as u64 - 1);
            bytes.clear();
            let read = agent.get(url).header("Range", range).call().map_err(Failure::from).and_then(|reply| {
                std::io::copy(&mut reply.into_body().into_reader(), &mut bytes).map_err(Failure::from)
            });
            match read {
                Ok(_) if bytes.len() == length => return Ok(bytes.into()),
                Err(failure) if wait > Duration::from_secs(60) => return Err(failure),
                Ok(_) if wait > Duration::from_secs(60) => return Err("short replies".into()),
                _ => std::thread::sleep(wait),
            }
            wait *= 2;
        }
    }
}

fn aws(arguments: &[&str], profile: Option<&str>) -> Result<String, Failure> {
    let output =
        Command::new("aws").args(arguments).args(profile.map(|name| ["--profile", name]).iter().flatten()).output()?;
    if !output.status.success() {
        return Err(String::from_utf8_lossy(&output.stderr).into());
    }
    Ok(String::from_utf8(output.stdout)?)
}

/// Whether a name is a main file's, `<first>-<end>.parquet`, and not a model's beside it.
fn is_main(name: &str) -> bool {
    let stem = name.strip_suffix(".parquet").unwrap_or_default();
    !stem.is_empty() && stem.bytes().all(|byte| byte.is_ascii_digit() || byte == b'-')
}

impl Source {
    /// Opens the main files under a local folder or an `s3://` prefix, in the order of the shuffle.
    pub fn open(folder: &str, profile: Option<&str>) -> Result<Self, Failure> {
        let mut found = Vec::new();
        if folder.starts_with("s3://") {
            let listed = aws(&["s3", "ls", folder], profile)?;
            let fields = listed.lines().map(|line| line.split_whitespace().collect::<Vec<_>>());
            let files: Vec<_> = fields.filter(|fields| fields.len() == 4 && is_main(fields[3])).collect();
            let sign = |fields: &Vec<&str>| {
                let url = aws(&["s3", "presign", &format!("{folder}{}", fields[3]), "--expires-in", "43200"], profile)?;
                Ok((fields[3].to_string(), Address::Remote(url.trim().to_string()), fields[2].parse()?))
            };
            found = files.par_iter().map(sign).collect::<Result<_, Failure>>()?;
        } else {
            for entry in std::fs::read_dir(folder)? {
                let (name, path) = (entry.as_ref().unwrap().file_name().into_string().unwrap(), entry?.path());
                if is_main(&name) {
                    let file = File::open(path)?;
                    let size = file.metadata()?.len();
                    found.push((name, Address::Local(file), size));
                }
            }
        }
        found.sort_by(|a, b| a.0.cmp(&b.0));
        let agent = ureq::Agent::config_builder().timeout_global(Some(Duration::from_secs(120))).build().new_agent();
        let stems = found.into_par_iter().map(|(_, address, size)| {
            let tail = address.read(&agent, size - 8, 8)?;
            let footer = u32::from_le_bytes(tail[..4].try_into()?) as usize;
            let footer = address.read(&agent, size - 8 - footer as u64, footer)?;
            let metadata = ArrowReaderMetadata::try_new(
                ParquetMetaDataReader::decode_metadata(&footer)?.into(),
                Default::default(),
            )?;
            Ok(Stem { address, size, metadata })
        });
        Ok(Self { stems: stems.collect::<Result<_, Failure>>()?, agent })
    }

    /// Every row group as its file, its place in the file and its first row in the shuffle.
    pub fn groups(&self) -> Vec<(usize, usize, u64)> {
        let mut first_row = 0;
        let mut groups = Vec::new();
        for (stem, file) in self.stems.iter().enumerate() {
            for (group, metadata) in file.metadata.metadata().row_groups().iter().enumerate() {
                groups.push((stem, group, first_row));
                first_row += metadata.num_rows() as u64;
            }
        }
        groups
    }

    pub fn group_rows(&self, stem: usize, group: usize) -> u64 {
        self.stems[stem].metadata.metadata().row_group(group).num_rows() as u64
    }

    pub fn rows(&self) -> u64 {
        self.stems.iter().map(|stem| stem.metadata.metadata().file_metadata().num_rows() as u64).sum()
    }

    pub fn read(&self, stem: usize, group: usize, columns: &[&str]) -> Result<RecordBatch, Failure> {
        const NEAR: u64 = 1 << 18;
        let Stem { address, size, metadata: opened } = &self.stems[stem];
        let schema = opened.parquet_schema();
        let mask = ProjectionMask::columns(schema, columns.iter().copied());
        let described = opened.metadata().row_group(group);
        let mut wanted: Vec<(u64, u64)> = (0..described.num_columns())
            .filter(|&leaf| mask.leaf_included(leaf))
            .map(|leaf| described.column(leaf).byte_range())
            .collect();
        wanted.sort_unstable();
        let mut merged: Vec<(u64, u64)> = Vec::new();
        for (first, length) in wanted {
            match merged.last_mut() {
                Some((start, whole)) if first <= *start + *whole + NEAR => *whole = first + length - *start,
                _ => merged.push((first, length)),
            }
        }
        let read = |(first, length): (u64, u64)| Ok((first, address.read(&self.agent, first, length as usize)?));
        let pieces = merged.into_iter().map(read).collect::<Result<_, Failure>>()?;
        let ranges = Ranges { size: *size, pieces };
        let batches = ParquetRecordBatchReaderBuilder::new_with_metadata(ranges, opened.clone())
            .with_projection(mask)
            .with_row_groups(vec![group])
            .with_batch_size(described.num_rows() as usize)
            .build()?
            .collect::<Result<Vec<_>, _>>()?;
        Ok(concat_batches(&batches[0].schema(), &batches)?)
    }
}

/// The wiki of a document and its page, the parts of a key that outlive a revision.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Page {
    pub wiki: u16,
    pub page: u32,
}

/// The fields of a 16-byte document or entity key, whose collection and page come first.
pub fn page_of(key: u128) -> Page {
    Page { wiki: (key >> 112) as u16, page: (key >> 80) as u32 }
}

#[derive(Clone, Copy)]
pub struct Link {
    pub start: usize,
    pub end: usize,
    pub section: usize,
    pub target: u128,
}

pub struct Document<'a> {
    pub key: u128,
    pub title: &'a str,
    /// The number of the Wikidata item, zero for none.
    pub item: u32,
    pub text: &'a str,
    pub sections: Vec<Section<'a>>,
    pub links: Vec<Link>,
}

pub const DOCUMENT_COLUMNS: [&str; 6] = ["key", "title", "entity", "text", "sections", "links"];

fn key_at(keys: &FixedSizeBinaryArray, row: usize) -> u128 {
    if keys.is_null(row) { 0 } else { u128::from_be_bytes(keys.value(row).try_into().unwrap()) }
}

fn field<'a>(array: &'a StructArray, name: &str) -> &'a dyn Array {
    array.column_by_name(name).expect("a field of USearchWiki's schema")
}

/// The documents of a batch that has `DOCUMENT_COLUMNS`, with the links that stand in the text and
/// reach a document.
pub fn documents(batch: &RecordBatch) -> Vec<Document<'_>> {
    let column = |name| batch.column_by_name(name).expect("a column of USearchWiki's schema");
    let (keys, items) = (column("key").as_fixed_size_binary(), column("entity").as_fixed_size_binary());
    let titles: &StringArray = column("title").as_string();
    let texts = column("text").as_string::<i64>();
    let (sections, links) = (column("sections").as_list::<i32>(), column("links").as_list::<i32>());
    let (section, link) = (sections.values().as_struct(), links.values().as_struct());
    let headings = field(section, "heading").as_string::<i32>();
    let levels = field(section, "level").as_primitive::<UInt8Type>();
    let number = |array: &'_ StructArray, name: &str| field(array, name).as_primitive::<UInt32Type>().clone();
    let (starts, ends) = (number(section, "start"), number(section, "end"));
    let spans = field(link, "span").as_struct();
    let (span_starts, span_ends) = (number(spans, "start"), number(spans, "end"));
    let places = field(link, "section").as_primitive::<UInt16Type>();
    let targets = field(link, "target").as_fixed_size_binary();

    let document = |row: usize| {
        let text = if texts.is_null(row) { "" } else { texts.value(row) };
        let section_range = sections.value_offsets()[row] as usize..sections.value_offsets()[row + 1] as usize;
        let link_range = links.value_offsets()[row] as usize..links.value_offsets()[row + 1] as usize;
        Document {
            key: key_at(keys, row),
            title: titles.value(row).trim(),
            item: page_of(key_at(items, row)).page,
            text,
            sections: section_range
                .map(|at| Section {
                    heading: if headings.is_null(at) { "" } else { headings.value(at).trim() },
                    level: levels.value(at),
                    text: text.get(starts.value(at) as usize..ends.value(at) as usize).unwrap_or_default(),
                })
                .collect(),
            links: link_range
                .filter(|&at| spans.is_valid(at) && targets.is_valid(at) && places.is_valid(at))
                .map(|at| Link {
                    start: span_starts.value(at) as usize,
                    end: span_ends.value(at) as usize,
                    section: places.value(at) as usize,
                    target: key_at(targets, at),
                })
                .collect(),
        }
    };
    (0..batch.num_rows()).map(document).collect()
}

/// The keys of a batch and the names of the wikis they belong to.
pub fn keys_and_wikis(batch: &RecordBatch) -> (Vec<u128>, Vec<(u16, String)>) {
    let keys = batch.column_by_name("key").expect("a key").as_fixed_size_binary();
    let keys: Vec<_> = (0..batch.num_rows()).map(|row| key_at(keys, row)).collect();
    let names = arrow::compute::cast(
        batch.column_by_name("collection").expect("a collection"),
        &arrow::datatypes::DataType::Utf8,
    );
    let names = names.expect("a dictionary of names");
    let names = names.as_string::<i32>();
    let mut wikis: Vec<_> =
        keys.iter().zip(names.iter()).map(|(&key, name)| (page_of(key).wiki, name.unwrap_or_default())).collect();
    wikis.sort_unstable();
    wikis.dedup();
    (keys, wikis.into_iter().map(|(wiki, name)| (wiki, name.trim_end_matches("wiki").to_string())).collect())
}
