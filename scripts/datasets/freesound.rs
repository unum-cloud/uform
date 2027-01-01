//! Freesound: general sounds with the titles and descriptions that their uploaders gave them.
//!
//! The hub's `benjamin-paine/freesound-laion-640k-commercial-16khz-full` ships the recordings that
//! carry a licence open to commercial use, 403,146 of them as MP3 at 16 kHz, each with its
//! `freesound_id`, its uploader and its licence as a number. `Meranti/CLAP_freesound` ships the
//! texts: for each `freesound_id` the uploader's title in `caption1`, the description in
//! `caption2`, and the licence as its address. A recording is stored in the bytes it has there. One
//! under a second, or whose description is under four words or repeats another's, is left out.
//!
//! Clotho is cut from Freesound, so every recording that one of Clotho's three parts names by its
//! `sound_id` is kept out of training: the validation and evaluation parts are tests, and the
//! development part trains already, with captions written by people. The text list's own
//! `freesound_no_overlap_meta.csv` is not used, since it still holds most of the validation part.
//! Ten sounds of the two tests carry no ID at their publisher and cannot be found by it.
//!
//! File: scripts/datasets/freesound.rs
//! Author: Ash Vardanian
//! Date: January 1, 2027

use std::collections::{HashMap, HashSet};
use std::fs::File;
use std::ops::Range;
use std::path::Path;
use std::process::{Command, Stdio};
use std::sync::Arc;

use anyhow::{Context, Result};
use arrow::array::{
    ArrayRef, AsArray, BooleanArray, FixedSizeBinaryBuilder, Float64Array, RecordBatch, StringArray, StringBuilder,
};
use arrow::compute::{cast, filter_record_batch};
use arrow::datatypes::{DataType, Int64Type, UInt64Type};
use forkunion as fu;
use parquet::arrow::ArrowWriter;

use crate::library::downloads_and_row_readers::{
    Dataset, Folders, Reader, Set, Source, batches, csv_column, glob_paths, repository_folder,
};
use crate::library::parquet_and_tar_shards;
use crate::library::row_keys_and_fingerprints::{sha256_many, uuid};
use crate::library::worker_pools_and_footprint::map_in_order;

const RECORDINGS: &str = "benjamin-paine/freesound-laion-640k-commercial-16khz-full";
const TEXTS: &str = "Meranti/CLAP_freesound";
const CLOTHO_FOLDER: &str = "clotho-metadata";
const CLOTHO_PARTS: [&str; 3] = ["development", "validation", "evaluation"];

pub const DATASET: Dataset = Dataset {
    name: "freesound",
    sources: &[
        Source::Hub {
            repository: RECORDINGS,
            revision: "c43a99517b038f1902bd2529e43ee72b3fc33688",
            patterns: &["data/*.parquet"],
        },
        Source::Hub {
            repository: TEXTS,
            revision: "9d4fe96213f03fb04e7ed70ac737b07c52bb9979",
            patterns: &["freesound_meta.csv"],
        },
        Source::Address {
            address: "https://zenodo.org/records/4783391/files/clotho_metadata_development.csv",
            folder: CLOTHO_FOLDER,
            size: None,
            sha256: None,
        },
        Source::Address {
            address: "https://zenodo.org/records/4783391/files/clotho_metadata_validation.csv",
            folder: CLOTHO_FOLDER,
            size: None,
            sha256: None,
        },
        Source::Address {
            address: "https://zenodo.org/records/4783391/files/clotho_metadata_evaluation.csv",
            folder: CLOTHO_FOLDER,
            size: None,
            sha256: None,
        },
    ],
    sets: &[Set { name: "freesound", folder: "freesound", reader: Reader::Shards(write) }],
};

const SHARD_BYTES: usize = 1 << 30;
const RECORDINGS_IN_GROUP: usize = 256;
/// The least that a recording trains with: its length, and the words of its description.
const LEAST_SECONDS: f64 = 1.0;
const LEAST_WORDS: usize = 4;

/// What an uploader wrote of a recording, in the arena of all texts.
struct Text {
    title: Range<usize>,
    description: Range<usize>,
    license: Range<usize>,
}

/// The texts of every recording, found by its `freesound_id`.
#[derive(Default)]
struct Texts {
    arena: String,
    by_id: HashMap<u64, Text>,
}

impl Texts {
    fn read(path: &Path) -> Result<Self> {
        let mut texts = Self::default();
        // A line break that the source did not quote in a description leaves a short row.
        let mut rows =
            csv::ReaderBuilder::new().flexible(true).from_path(path).with_context(|| path.display().to_string())?;
        let columns = ["freesound_id", "caption1", "caption2", "license"];
        let headers = rows.headers()?.clone();
        let [id, title, description, license] = columns.map(|name| csv_column(&headers, name));
        let (id, title, description, license) = (id?, title?, description?, license?);
        let mut row = csv::StringRecord::new();
        while rows.read_record(&mut row)? {
            let (Some(number), Some(title), Some(description), Some(license)) =
                (row.get(id), row.get(title), row.get(description), row.get(license))
            else {
                continue;
            };
            let Ok(number) = number.parse() else { continue };
            let mut add = |text: &str| {
                let start = texts.arena.len();
                texts.arena.push_str(text);
                start..texts.arena.len()
            };
            let text = Text { title: add(title), description: add(description), license: add(license) };
            texts.by_id.insert(number, text);
        }
        Ok(texts)
    }

    fn text(&self, range: &Range<usize>) -> Option<&str> {
        Some(&self.arena[range.clone()]).filter(|text| !text.is_empty())
    }
}

/// The part of Clotho that names each of its sounds, by the sound's ID at Freesound.
fn read_clotho_parts(folder: &Path) -> Result<HashMap<u64, &'static str>> {
    let mut parts = HashMap::new();
    // The development part is read last, so a sound that a test names too counts as the test's.
    for part in CLOTHO_PARTS.into_iter().rev() {
        let path = folder.join(format!("clotho_metadata_{part}.csv"));
        let mut rows =
            csv::ReaderBuilder::new().flexible(true).from_path(&path).with_context(|| path.display().to_string())?;
        let id = rows.byte_headers()?.iter().position(|header| header == b"sound_id").context("no sound_id")?;
        // The file names of Clotho are Latin-1, so its rows are read as bytes.
        let mut row = csv::ByteRecord::new();
        while rows.read_byte_record(&mut row)? {
            let number = row.get(id).and_then(|number| std::str::from_utf8(number).ok()?.trim().parse().ok());
            if let Some(number) = number {
                parts.entry(number).or_insert(part);
            }
        }
    }
    Ok(parts)
}

/// The shards of one subset, each closed once it holds `SHARD_BYTES` of recordings.
struct Subset {
    folder: std::path::PathBuf,
    name: &'static str,
    shard: usize,
    bytes: usize,
    rows: usize,
    out: Option<ArrowWriter<File>>,
}

impl Subset {
    fn write(&mut self, batch: &RecordBatch, bytes: usize) -> Result<()> {
        if batch.num_rows() == 0 {
            return Ok(());
        }
        if self.out.is_none() {
            let path = self.folder.join(format!("{}-{:05}.parquet", self.name, self.shard));
            let writer = parquet_and_tar_shards::writer(File::create_new(&path)?, batch.schema(), RECORDINGS_IN_GROUP)?;
            self.out = Some(writer);
        }
        self.out.as_mut().context("no shard is open")?.write(batch)?;
        (self.bytes, self.rows) = (self.bytes + bytes, self.rows + batch.num_rows());
        if self.bytes >= SHARD_BYTES {
            self.close()?;
        }
        Ok(())
    }

    fn close(&mut self) -> Result<()> {
        if let Some(out) = self.out.take() {
            out.close()?;
            (self.shard, self.bytes) = (self.shard + 1, 0);
        }
        Ok(())
    }
}

/// Where a recording goes.
#[derive(Clone, Copy, PartialEq, Debug)]
enum Place {
    Train,
    /// One of Clotho's parts names it, whatever else is true of it.
    Clotho,
    WithoutText,
    /// It is shorter than `LEAST_SECONDS`, or its description is under `LEAST_WORDS` or repeats one
    /// already packed. It is written nowhere.
    Uninformative,
    /// It has no length that a decoder can tell, and is written nowhere.
    Undecoded,
}

impl Place {
    /// Adds the description to those `packed` where the recording goes to training.
    fn of<'text>(
        clotho_part: Option<&str>,
        title: &str,
        description: &'text str,
        seconds: Option<f64>,
        packed: &mut HashSet<&'text str>,
    ) -> Self {
        let Some(seconds) = seconds else { return Self::Undecoded };
        if clotho_part.is_some() {
            return Self::Clotho;
        }
        if title.is_empty() && description.is_empty() {
            return Self::WithoutText;
        }
        let is_described = description.split_whitespace().nth(LEAST_WORDS - 1).is_some();
        if seconds >= LEAST_SECONDS && is_described && packed.insert(description.trim()) {
            Self::Train
        } else {
            Self::Uninformative
        }
    }
}

/// How long a recording runs, as ffprobe reads it from a file of its bytes, or nothing where it
/// reads no length above zero.
fn probe_seconds(file: &[u8], path: &Path) -> Result<Option<f64>> {
    std::fs::write(path, file).with_context(|| path.display().to_string())?;
    let mut probe = Command::new("ffprobe");
    probe.args(["-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0"]).arg(path);
    let read = probe.stdin(Stdio::null()).output().context("ffprobe does not start")?;
    let seconds = std::str::from_utf8(&read.stdout).ok().and_then(|seconds| seconds.trim().parse::<f64>().ok());
    Ok(seconds.filter(|seconds| seconds.is_finite() && *seconds > 0.0))
}

/// Returns the recordings of the source and the ones written for training.
fn write(&Folders { download, output, .. }: &Folders, pool: &mut fu::ThreadPool) -> Result<(usize, usize)> {
    let downloads = download.parent().context("the download has no folder above it")?;
    let texts = Texts::read(&downloads.join(repository_folder(TEXTS)).join("freesound_meta.csv"))?;
    let clotho = read_clotho_parts(&downloads.join(CLOTHO_FOLDER))?;
    let train = parquet_and_tar_shards::train_folder(output, "freesound", "v4")?;
    let test = output.join("freesound/v4/test");
    std::fs::create_dir_all(&test)?;
    let subset = |folder, name| Subset { folder, name, shard: 0, bytes: 0, rows: 0, out: None };
    let mut subsets =
        [subset(train, "all"), subset(test.clone(), "excluded-overlap-clotho"), subset(test, "excluded-without-text")];
    let probes = output.join("freesound/.probes");
    std::fs::create_dir_all(&probes)?;
    let (mut read, mut undecoded, mut uninformative) = (0, 0, 0);
    let (mut digests, mut packed) = (Vec::new(), HashSet::new());
    for path in glob_paths(download, "data/*.parquet")? {
        for batch in batches(&path, &["audio", "username", "freesound_id", "license"])? {
            let batch = batch?;
            let rows = batch.num_rows();
            read += rows;
            let audio = batch.column_by_name("audio").context("no audio")?;
            let stored = audio.as_struct().column_by_name("bytes").context("an audio without bytes")?;
            let stored = cast(stored, &DataType::LargeBinary)?;
            let files: Vec<&[u8]> = stored.as_binary::<i64>().iter().map(Option::unwrap_or_default).collect();
            digests.clear();
            sha256_many(&files, &mut digests)?;
            let ids = cast(batch.column_by_name("freesound_id").context("no freesound_id")?, &DataType::UInt64)?;
            let ids = ids.as_primitive::<UInt64Type>();
            let codes = cast(batch.column_by_name("license").context("no license")?, &DataType::Int64)?;

            let seconds =
                map_in_order(pool, rows, |row| probe_seconds(files[row], &probes.join(format!("{row}.mp3"))))?;
            let seconds: Vec<Option<f64>> = seconds.into_iter().collect::<Result<_>>()?;
            let (mut keys, mut items) = (FixedSizeBinaryBuilder::new(32), FixedSizeBinaryBuilder::new(16));
            let (mut titles, mut descriptions, mut licenses) =
                (StringBuilder::new(), StringBuilder::new(), StringBuilder::new());
            let (mut parts, mut places) = (StringBuilder::new(), Vec::with_capacity(rows));
            for row in 0..rows {
                keys.append_value(digests[row])?;
                items.append_value(uuid("file", &[&digests[row]]))?;
                let text = texts.by_id.get(&ids.value(row));
                titles.append_option(text.and_then(|text| texts.text(&text.title)));
                descriptions.append_option(text.and_then(|text| texts.text(&text.description)));
                licenses.append_option(text.and_then(|text| texts.text(&text.license)));
                let part = clotho.get(&ids.value(row)).copied();
                parts.append_option(part);
                let [title, description] = text
                    .map_or([""; 2], |text| [&text.title, &text.description].map(|range| &texts.arena[range.clone()]));
                places.push(Place::of(part, title, description, seconds[row], &mut packed));
            }
            let items: ArrayRef = Arc::new(items.finish());
            let text = |text: &'static str| Arc::new(StringArray::from(vec![text; rows])) as ArrayRef;
            let columns: [(&str, ArrayRef, bool); 14] = [
                ("key", Arc::new(keys.finish()), false),
                ("audio", audio.clone(), true),
                ("dataset", text("freesound"), true),
                ("domain", text("general"), true),
                ("license", Arc::new(licenses.finish()), true),
                ("source_license", Arc::new(codes.as_primitive::<Int64Type>().clone()), true),
                ("freesound_id", Arc::new(ids.clone()), true),
                ("username", batch.column_by_name("username").context("no username")?.clone(), true),
                ("original_title", Arc::new(titles.finish()), true),
                ("original_description", Arc::new(descriptions.finish()), true),
                ("clotho_part", Arc::new(parts.finish()), true),
                ("stored_seconds", Arc::new(Float64Array::from(seconds)), true),
                ("item", items.clone(), false),
                ("source", items, false),
            ];
            let whole = RecordBatch::try_from_iter_with_nullable(columns)?;
            undecoded += places.iter().filter(|&&place| place == Place::Undecoded).count();
            uninformative += places.iter().filter(|&&place| place == Place::Uninformative).count();
            for (subset, place) in subsets.iter_mut().zip([Place::Train, Place::Clotho, Place::WithoutText]) {
                let here: BooleanArray = places.iter().map(|&found| Some(found == place)).collect();
                let bytes = files.iter().zip(&places).filter(|&(_, &found)| found == place).map(|(file, _)| file.len());
                subset.write(&filter_record_batch(&whole, &here)?, bytes.sum())?;
            }
        }
    }
    subsets.iter_mut().try_for_each(Subset::close)?;
    std::fs::remove_dir_all(&probes)?;
    let [kept, named, silent] = subsets.map(|subset| subset.rows);
    println!(
        "freesound: {named} named by Clotho, {silent} without any text, {undecoded} that do not decode, \
         {uninformative} short, barely described or described as another"
    );
    Ok((read, kept))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_a_described_recording_that_clotho_does_not_name_trains() {
        let folder = tempfile::tempdir().unwrap();
        let rows = [("development", &["7"][..]), ("validation", &["8", "Not found"]), ("evaluation", &["9", "7"])];
        for (part, ids) in rows {
            // A file name of Clotho in Latin-1, which is no UTF-8.
            let mut list = b"file_name,sound_id\n".to_vec();
            ids.iter().for_each(|id| list.extend([b"br\xFBl\xE9e.wav,", id.as_bytes(), b"\n"].concat()));
            std::fs::write(folder.path().join(format!("clotho_metadata_{part}.csv")), list).unwrap();
        }
        let parts = read_clotho_parts(folder.path()).unwrap();
        // A sound that a test and the development part both name is the test's.
        assert_eq!(parts.get(&7), Some(&"evaluation"));
        assert_eq!((parts.get(&8), parts.get(&9), parts.len()), (Some(&"validation"), Some(&"evaluation"), 3));
        let (mut packed, rain) = (HashSet::new(), "Rain on a tin roof");
        assert_eq!(Place::of(parts.get(&7).copied(), "", rain, Some(3.0), &mut packed), Place::Clotho);
        assert_eq!(Place::of(None, "", "", Some(3.0), &mut packed), Place::WithoutText);
        assert_eq!(Place::of(None, "", rain, None, &mut packed), Place::Undecoded);
        assert_eq!(Place::of(None, "", rain, Some(0.9), &mut packed), Place::Uninformative);
        assert_eq!(Place::of(None, rain, "Rain on roof", Some(3.0), &mut packed), Place::Uninformative);
        // None of the recordings left out above keeps the description from the first that trains.
        assert_eq!(Place::of(None, "", rain, Some(3.0), &mut packed), Place::Train);
        assert_eq!(Place::of(None, "", rain, Some(3.0), &mut packed), Place::Uninformative);
    }
}
