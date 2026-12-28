//! Finds the training pictures that are a picture of a frozen test, resized, re-encoded or lightly
//! cropped.
//!
//! File: scripts/tools/picture_check.rs
//! Author: Ash Vardanian
//! Date: December 27, 2026

mod picture_check_control;
mod picture_check_hash;

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::fs::{self, File};
use std::ops::Range;
use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
use std::time::Instant;

use anyhow::{Context, Result, ensure};
use arrow::array::{Array, AsArray};
use arrow::compute::cast;
use arrow::datatypes::{DataType, UInt64Type};
use clap::Parser;
use corpus_tools::{rows, shards};
use parquet::arrow::ProjectionMask;
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
use rayon::prelude::*;
use turbojpeg::Decompressor;

use picture_check_hash::{Coarse, Difference, Hash, Picture, WINDOWS, decode};

/// Pairs further apart than this in the coarse hash's 128 bits are not compared by the fine one.
const COARSE_LIMIT: u32 = 36;
/// The same for copies that were only encoded again or resized.
const SAME_PICTURE_COARSE_LIMIT: u32 = 12;
/// Coarse hashes compared at once, half a megabyte of them, so that they stay in a core's cache for
/// many pictures.
const BLOCK: usize = 32_768;
/// Of altered copies of pictures, 99% of those that were only encoded again or resized are within
/// both limits.
const SAME_PICTURE_DISTANCE: u32 = 40;
const SAME_PICTURE_LIKENESS: f64 = 0.97;
/// Pictures read at once, some 50 MB of them.
const CHUNK: usize = 1024;

#[derive(Parser)]
#[command(about = "Finds the training pictures that are a picture of a frozen test")]
struct Arguments {
    /// Globs of training shards under the root, as `open-images/*/train/*.parquet`
    #[arg(required = true)]
    shards: Vec<String>,
    /// Folder of the training sets, whose first level names the dataset
    #[arg(long)]
    root: PathBuf,
    /// Folder for `<dataset>.tsv`, the rows to cut, and `borderline/<dataset>.tsv`; a dataset that
    /// has its file is left out
    #[arg(long)]
    output: PathBuf,
    /// Folders of tests, each holding `test/*.parquet`
    #[arg(long, value_delimiter = ',', required_unless_present_any = ["control", "own_tests"])]
    tests: Vec<PathBuf>,
    /// Instead of tests, look for the same pictures, whole, in these test shards of the set itself
    #[arg(long, num_args = 1..)]
    own_tests: Vec<String>,
    /// Instead of tests, look for altered copies of this many of the training pictures
    #[arg(long)]
    control: Option<usize>,
}

/// Where the pictures of a shard lie in its tar.
struct Shard {
    path: PathBuf,
    ranges: Vec<(u64, usize)>,
}

impl Shard {
    fn open(path: PathBuf) -> Result<Self> {
        let builder = ParquetRecordBatchReaderBuilder::try_new(File::open(&path)?)?;
        let names = ["tar_byte_offset", "tar_byte_length"];
        let mask = ProjectionMask::columns(builder.parquet_schema(), names);
        let mut ranges = Vec::new();
        for batch in builder.with_projection(mask).build()? {
            let batch = batch?;
            let [offsets, lengths] = names.map(|name| {
                let column = batch.column_by_name(name).with_context(|| format!("no column {name}"))?;
                ensure!(column.null_count() == 0, "{name} has nulls");
                Ok(cast(column, &DataType::UInt64)?.as_primitive::<UInt64Type>().clone())
            });
            let (offsets, lengths) = (offsets?, lengths?);
            ranges.extend(offsets.values().iter().zip(lengths.values()).map(|(&at, &length)| (at, length as usize)));
        }
        Ok(Self { path, ranges })
    }

    fn open_tar(&self) -> Result<File> {
        Ok(File::open(self.path.with_extension("tar"))?)
    }

    fn read(&self, row: usize) -> Result<Vec<u8>> {
        let (offset, length) = self.ranges[row];
        let mut jpeg = vec![0; length];
        self.open_tar()?.read_exact_at(&mut jpeg, offset)?;
        Ok(jpeg)
    }

    /// Visits the pictures of some rows, read together unless other bytes between them are more
    /// than they are.
    fn visit(&self, rows: Range<usize>, bytes: &mut Vec<u8>, visit: &mut impl FnMut(usize, &[u8])) -> Result<()> {
        let ranges = &self.ranges[rows.clone()];
        let start = ranges.iter().map(|&(offset, _)| offset).min().context("no rows")?;
        let end = ranges.iter().map(|&(offset, length)| offset + length as u64).max().context("no rows")?;
        let wanted: usize = ranges.iter().map(|&(_, length)| length).sum();
        if rows.len() > 1 && (end - start) as usize > 2 * (wanted + 1024 * rows.len()) {
            let middle = rows.start + rows.len() / 2;
            self.visit(rows.start..middle, bytes, visit)?;
            return self.visit(middle..rows.end, bytes, visit);
        }
        bytes.resize((end - start) as usize, 0);
        shards::retry(&self.path, || Ok(self.open_tar()?.read_exact_at(bytes, start)?))?;
        for (row, &(offset, length)) in rows.zip(ranges) {
            let at = (offset - start) as usize;
            visit(row, &bytes[at..at + length]);
        }
        Ok(())
    }
}

/// The pictures looked for.
struct Tests {
    labels: Vec<String>,
    keys: Vec<String>,
    /// How many windows of a picture are compared, and how near the coarse hashes of two must be.
    windows: usize,
    limit: u32,
    /// The whole frames, and apart from them every window of every picture.
    whole: Vec<Coarse>,
    coarse: Vec<Coarse>,
    hashes: Vec<Hash>,
}

/// A picture looked for: its label, its key, and the hashes of its windows, the whole frame first.
type TestPicture = (String, String, Vec<(Coarse, Hash)>);

fn test_picture(label: String, key: String, picture: &Picture, windows: usize) -> TestPicture {
    (label, key, (0..windows).map(|window| (picture.coarse[window], picture.hash(window))).collect())
}

impl Tests {
    fn new(pictures: Vec<TestPicture>, windows: usize, limit: u32) -> Self {
        let count = pictures.len();
        let mut tests = Self {
            labels: Vec::with_capacity(count),
            keys: Vec::with_capacity(count),
            windows,
            limit,
            whole: Vec::with_capacity(count),
            coarse: Vec::with_capacity(count * windows),
            hashes: Vec::with_capacity(count * windows),
        };
        for (label, key, hashes) in pictures {
            tests.labels.push(label);
            tests.keys.push(key);
            tests.whole.push(hashes[0].0);
            for (coarse, hash) in hashes {
                tests.coarse.push(coarse);
                tests.hashes.push(hash);
            }
        }
        tests
    }

    /// The tests near each training picture: its whole frame beside every window of theirs, and the
    /// other way around.
    fn near(&self, pictures: &[(usize, Picture)], near: &mut Vec<u32>) -> Vec<(usize, Match)> {
        // The picture, its window, the test and the test's window.
        let mut pairs = Vec::<(usize, usize, usize, usize)>::new();
        for (block, hashes) in self.coarse.chunks(BLOCK).enumerate() {
            for (at, (_, picture)) in pictures.iter().enumerate() {
                collect_near(&picture.coarse[0], hashes, self.limit, near);
                let places = near.iter().map(|&place| block * BLOCK + place as usize);
                pairs.extend(places.map(|place| (at, 0, place / self.windows, place % self.windows)));
            }
        }
        for (at, (_, picture)) in pictures.iter().enumerate() {
            for (window, coarse) in picture.coarse.iter().enumerate().take(self.windows).skip(1) {
                collect_near(coarse, &self.whole, self.limit, near);
                pairs.extend(near.iter().map(|&test| (at, window, test as usize, 0)));
            }
        }
        pairs.sort_unstable();
        let mut matches = Vec::new();
        for pairs in pairs.chunk_by(|left, right| left.0 == right.0) {
            let (row, picture) = &pictures[pairs[0].0];
            let mut best = BTreeMap::<usize, Match>::new();
            let mut hashes = [const { None }; WINDOWS];
            for &(_, ours, test, theirs) in pairs {
                let difference = Difference::new(
                    hashes[ours].get_or_insert_with(|| picture.hash(ours)),
                    &self.hashes[test * self.windows + theirs],
                );
                let rank = |difference: &Difference| (!difference.is_same(), difference.distance);
                let is_match = match self.windows {
                    1 => is_same_picture(&difference),
                    _ => difference.is_same() || difference.is_borderline(),
                };
                if is_match && best.get(&test).is_none_or(|known| rank(&difference) < rank(&known.difference)) {
                    best.insert(test, Match { test, difference });
                }
            }
            matches.extend(best.into_values().map(|found| (*row, found)));
        }
        matches
    }
}

/// Whether one was only encoded again or resized to make the other.
fn is_same_picture(difference: &Difference) -> bool {
    difference.distance <= SAME_PICTURE_DISTANCE && difference.likeness >= SAME_PICTURE_LIKENESS
}

/// Fills `near` with the places of the hashes within `limit`.
fn collect_near(hash: &Coarse, hashes: &[Coarse], limit: u32, near: &mut Vec<u32>) {
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx512f,avx512vl,avx512bw,avx512vpopcntdq,popcnt")]
    fn collect_near_avx512(hash: &Coarse, hashes: &[Coarse], limit: u32, near: &mut Vec<u32>) {
        collect_near_scalar(hash, hashes, limit, near)
    }
    near.clear();
    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("avx512vpopcntdq") && is_x86_feature_detected!("avx512bw") {
        // SAFETY: the features were just found.
        return unsafe { collect_near_avx512(hash, hashes, limit, near) };
    }
    collect_near_scalar(hash, hashes, limit, near)
}

#[inline(always)]
fn collect_near_scalar(hash: &Coarse, hashes: &[Coarse], limit: u32, near: &mut Vec<u32>) {
    const LANES: usize = 64;
    for (block, others) in hashes.chunks(LANES).enumerate() {
        let mut distances = [u64::MAX; LANES];
        for (distance, other) in distances.iter_mut().zip(others) {
            *distance = (hash[0] ^ other[0]).count_ones() as u64 + (hash[1] ^ other[1]).count_ones() as u64;
        }
        if distances.iter().fold(false, |any, &distance| any | (distance <= limit as u64)) {
            let places = (0..others.len()).filter(|&at| distances[at] <= limit as u64);
            near.extend(places.map(|at| (block * LANES + at) as u32));
        }
    }
}

struct Match {
    test: usize,
    difference: Difference,
}

/// The key of every item, empty where it has none.
fn read_keys(path: &Path) -> Result<Vec<String>> {
    let builder = ParquetRecordBatchReaderBuilder::try_new(File::open(path)?)?;
    let mask = ProjectionMask::columns(builder.parquet_schema(), ["key"]);
    let mut keys = Vec::new();
    for batch in builder.with_projection(mask).build()? {
        keys.extend(batch?.column(0).as_string::<i32>().iter().map(|key| key.unwrap_or_default().to_string()));
    }
    Ok(keys)
}

fn read_tests(folders: &[PathBuf]) -> Result<Vec<TestPicture>> {
    let mut pictures = Vec::new();
    for folder in folders {
        let name = folder.file_name().and_then(|name| name.to_str()).context("the test has no name")?;
        let shards = shards::find_shards(folder, &["test/*.parquet".to_string()])?;
        let mut first_item = 0;
        for shard in shards.into_iter().map(Shard::open) {
            let shard = shard?;
            let every: Vec<usize> = (0..shard.ranges.len()).collect();
            let keys = read_keys(&shard.path)?;
            let decoded = every.par_iter().map_init(Decompressor::new, |decompressor, &row| {
                let picture =
                    decode(&shard.read(row)?, decompressor.as_mut().map_err(|error| anyhow::anyhow!("{error}"))?)?;
                Ok(test_picture(format!("{name} item {}", first_item + row), keys[row].clone(), &picture, WINDOWS))
            });
            let decoded: Vec<Result<_>> = decoded.collect();
            let before = pictures.len();
            let mut failures = decoded.into_iter().filter_map(|one| one.map(|picture| pictures.push(picture)).err());
            let failure = failures.next();
            let failed = failures.count() + failure.is_some() as usize;
            if let Some(failure) = failure {
                println!("{name}: {failed} items of {} not read, the first: {failure:#}", every.len());
            }
            ensure!(pictures.len() > before, "{name} has no pictures");
            first_item += every.len();
        }
    }
    Ok(pictures)
}

/// Every picture of the test shards once, by its key, which is a hash of the file.
fn read_own_tests(shards: &[Shard], root: &Path) -> Result<Vec<TestPicture>> {
    let mut seen = HashSet::new();
    let mut chosen = Vec::new();
    for shard in shards {
        let place = shard.path.strip_prefix(root)?.with_extension("").display().to_string();
        let keys = shards::retry(&shard.path, || read_keys(&shard.path))?.into_iter().enumerate();
        let keys: Vec<(usize, String)> = keys.filter(|(_, key)| seen.insert(key.clone())).collect();
        let keys: Vec<Vec<(usize, String)>> = keys.chunks(CHUNK).map(<[_]>::to_vec).collect();
        chosen.extend(keys.into_iter().map(|keys| (shard, place.clone(), keys)));
    }
    let state = || (Decompressor::new().expect("no JPEG decoder"), Vec::new());
    let read = chosen.par_iter().with_max_len(1).map_init(state, |(decompressor, jpegs), (shard, place, keys)| {
        let mut pictures = Vec::with_capacity(keys.len());
        let by_row: HashMap<usize, &String> = keys.iter().map(|(row, key)| (*row, key)).collect();
        let (first, last) = (*by_row.keys().min().context("no rows")?, *by_row.keys().max().context("no rows")?);
        shard.visit(first..last + 1, jpegs, &mut |row, jpeg| {
            if let (Some(key), Ok(picture)) = (by_row.get(&row), decode(jpeg, decompressor)) {
                pictures.push(test_picture(format!("{place} row {row}"), key.to_string(), &picture, 1));
            }
        })?;
        Ok(pictures)
    });
    let pictures: Vec<TestPicture> = read.collect::<Result<Vec<_>>>()?.into_iter().flatten().collect();
    println!("{} of {} distinct pictures read from {} test shards", pictures.len(), seen.len(), shards.len());
    Ok(pictures)
}

fn check_dataset(root: &Path, output: &Path, dataset: &str, shards: &[Shard], tests: &Tests) -> Result<()> {
    let start = Instant::now();
    let chunks: Vec<(usize, usize)> = (0..shards.len())
        .flat_map(|shard| (0..shards[shard].ranges.len()).step_by(CHUNK).map(move |first| (shard, first)))
        .collect();
    let (bytes, unread) = (AtomicUsize::new(0), AtomicUsize::new(0));
    let state = || (Decompressor::new().expect("no JPEG decoder"), Vec::new(), Vec::new());
    let found = chunks.par_iter().with_max_len(1).map_init(state, |(decompressor, jpegs, near), &(at, first)| {
        let (mut pictures, shard) = (Vec::with_capacity(CHUNK), &shards[at]);
        shard.visit(first..(first + CHUNK).min(shard.ranges.len()), jpegs, &mut |row, jpeg| {
            bytes.fetch_add(jpeg.len(), Relaxed);
            match decode(jpeg, decompressor) {
                Ok(picture) => pictures.push((row, picture)),
                Err(error) => {
                    if unread.fetch_add(1, Relaxed) < 5 {
                        println!("not read: row {row} of {}: {error:#}", shard.path.display());
                    }
                }
            }
        })?;
        Ok(tests.near(&pictures, near).into_iter().map(|(row, each)| (at, row, each)).collect::<Vec<_>>())
    });
    let found: Vec<(usize, usize, Match)> = found.collect::<Result<Vec<_>>>()?.into_iter().flatten().collect();
    let seconds = start.elapsed().as_secs_f64();
    let count: usize = shards.iter().map(|shard| shard.ranges.len()).sum();

    let lists = found.par_chunk_by(|left, right| left.0 == right.0).map(|matches| -> Result<Vec<_>> {
        let path = &shards[matches[0].0].path;
        let rows = matches.iter().map(|&(_, row, _)| row).collect::<BTreeSet<_>>().into_iter().collect::<Vec<_>>();
        let names = shards::retry(path, || rows::name_rows(path, &rows))?;
        let shard = path.strip_prefix(root)?.to_str().context("the path is not UTF-8")?;
        let line = |(_, row, each): &(usize, usize, Match)| {
            let (name, distance, at) = (&names[row], each.difference.distance.to_string(), row.to_string());
            let (label, likeness) = (&tests.labels[each.test], format!("{:.2}", each.difference.likeness));
            let detail_likeness = format!("{:.2}", each.difference.detail_likeness);
            let test_key = &tests.keys[each.test];
            let kind = match &each.difference {
                _ if *test_key == name.key => "same file",
                difference if is_same_picture(difference) => "same picture",
                _ => "near copy",
            };
            let mut line = String::new();
            let named = [dataset, shard, &name.key, &name.fingerprint, "picture", label, &distance, &at];
            rows::write_line(&[&named[..], &[test_key, &likeness, &detail_likeness, kind]].concat(), &mut line);
            (each.difference.is_same(), line)
        };
        Ok(matches.iter().map(line).collect())
    });
    let lists: Vec<(bool, String)> = lists.collect::<Result<Vec<_>>>()?.into_iter().flatten().collect();
    let header =
        "dataset\tshard\tkey\trow_sha256\trole\ttest\tdistance\trow\ttest_key\tlikeness\tdetail_likeness\tkind\n";
    let mut written = 0;
    for (folder, is_same) in [(output.join("borderline"), false), (output.to_path_buf(), true)] {
        let lines = lists.iter().filter(|(same, _)| *same == is_same).map(|(_, line)| line.as_str());
        let table: String = std::iter::once(header).chain(lines).collect();
        fs::write(shards::list_path(&folder, dataset), &table)?;
        written += table.len();
    }
    let cut: BTreeSet<_> =
        found.iter().filter(|(.., each)| each.difference.is_same()).map(|(shard, row, _)| (shard, row)).collect();
    // By test: its pictures found in training, and the pictures that are only borderline.
    let mut totals = BTreeMap::<&str, [BTreeSet<usize>; 2]>::new();
    for (_, _, each) in &found {
        let test = tests.labels[each.test].split(' ').next().unwrap();
        totals.entry(test).or_default()[!each.difference.is_same() as usize].insert(each.test);
    }
    let totals = totals.iter().map(|(test, [same, borderline])| {
        format!("{test} {} and {} borderline", same.len(), borderline.difference(same).count())
    });
    println!(
        "{dataset}\t{}\t{count}\t{}\t{}\t{seconds:.0}\t{:.0}\t{:.0}\t{written}\t{}",
        shards.len(),
        unread.into_inner(),
        cut.len(),
        count as f64 / seconds,
        bytes.into_inner() as f64 / 1e6 / seconds,
        totals.collect::<Vec<_>>().join(", ")
    );
    Ok(())
}

fn main() -> Result<()> {
    let arguments = Arguments::parse();
    let datasets = shards::unchecked_datasets(&arguments.root, &arguments.shards, &arguments.output)?;
    fs::create_dir_all(arguments.output.join("borderline"))?;
    let open = |paths: &[PathBuf]| -> Result<Vec<Shard>> {
        paths.par_iter().map(|path| shards::retry(path, || Shard::open(path.clone()))).collect()
    };

    let start = Instant::now();
    let tests = if let Some(count) = arguments.control {
        let shards = open(&datasets.first().context("nothing to check")?.1)?;
        let copies = picture_check_control::altered_copies(&shards, count)?.into_iter();
        let copies = copies.map(|(label, key, picture)| test_picture(label, key, &picture, WINDOWS)).collect();
        Tests::new(copies, WINDOWS, COARSE_LIMIT)
    } else if !arguments.own_tests.is_empty() {
        let shards = open(&shards::find_shards(&arguments.root, &arguments.own_tests)?)?;
        Tests::new(read_own_tests(&shards, &arguments.root)?, 1, SAME_PICTURE_COARSE_LIMIT)
    } else {
        Tests::new(read_tests(&arguments.tests)?, WINDOWS, COARSE_LIMIT)
    };
    println!("{} test pictures, {:.1} s", tests.labels.len(), start.elapsed().as_secs_f64());
    println!(
        "dataset\tshards\tpictures\tnot read\tto cut\tseconds\tpictures/s\tMB/s\tbytes written\ttest pictures found"
    );
    for (dataset, paths) in &datasets {
        let shards = open(paths)?;
        check_dataset(&arguments.root, &arguments.output, dataset, &shards, &tests).with_context(|| dataset.clone())?;
    }
    println!("peak memory {}", shards::peak_memory()?);
    Ok(())
}
