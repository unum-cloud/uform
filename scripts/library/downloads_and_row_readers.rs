//! What a dataset file is written against: how it says where its download comes from and which sets
//! its rows make, and what its reader fills. A reader lists films with the spans of their texts,
//! offers pictures with what the source says of them, or offers pairs of texts to a draw.
//!
//! File: scripts/library/downloads_and_row_readers.rs
//! Author: Ash Vardanian
//! Date: December 28, 2026

use std::collections::BTreeSet;
use std::fs::File;
use std::io::{BufRead, Read as _};
use std::ops::Range;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, ensure};
use arrow::array::{AsArray, LargeStringArray, RecordBatch};
use arrow::compute::cast;
use arrow::datatypes::DataType;
use fast_image_resize::{PixelType, Resizer, images};
use forkunion as fu;
use parquet::arrow::ProjectionMask;
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
use stringzilla as sz;
use turbojpeg::{Compressor, Decompressor, Image, PixelFormat, Subsamp};

use crate::library::row_keys_and_fingerprints::{Uuid, sha256_many, uuid};
use crate::library::worker_pools_and_footprint::try_fold;

/// A dataset: where its download comes from, and the sets its rows make.
pub struct Dataset {
    /// The dataset's folder in the bucket, which names its file here too.
    pub name: &'static str,
    /// What `fetch_downloads_by_ranges source` takes; nothing where the files are fetched by hand.
    pub sources: &'static [Source],
    /// Nothing where the rows are read as they are fetched.
    pub sets: &'static [Set],
}

/// Where a part of a download lives.
#[derive(Clone, Copy)]
pub enum Source {
    /// A dataset on the Hugging Face hub at a revision, its files chosen by globs; a glob after `!`
    /// leaves paths out.
    Hub { repository: &'static str, revision: &'static str, patterns: &'static [&'static str] },
    /// One file at a plain address, which lands in a folder of its own.
    Address { address: &'static str, folder: &'static str, size: Option<u64>, sha256: Option<&'static str> },
}

/// The folder that a repository of the hub is fetched into.
pub fn repository_folder(repository: &str) -> String {
    repository.replace('/', "--")
}

impl Dataset {
    /// The dataset's own folder under `downloads`, named after it where it is fetched by hand.
    pub fn download_folder(&self, downloads: &Path) -> PathBuf {
        match self.sources.first() {
            Some(Source::Hub { repository, .. }) => downloads.join(repository_folder(repository)),
            Some(Source::Address { folder, .. }) => downloads.join(folder),
            None => downloads.join(self.name),
        }
    }
}

/// A set that `pack_downloads_into_shards` makes, by the name it is asked for.
#[derive(Clone, Copy)]
pub struct Set {
    pub name: &'static str,
    /// The set's folder in the bucket.
    pub folder: &'static str,
    pub reader: Reader,
}

/// How the rows of a set are read from its download.
#[derive(Clone, Copy)]
pub enum Reader {
    /// Offers every picture, each worker to its own, under the domain its rows name.
    Pictures {
        domain: &'static str,
        read: ReadPictures,
    },
    Films(FilmReader),
    /// Offers every pair of texts to the draws, each worker to its own, for two columns.
    Pairs {
        columns: [&'static str; 2],
        read: ReadPairs,
    },
    /// Writes shards whose rows have a shape of their own, and returns the rows read and written.
    Shards(WriteShards),
}

pub type ReadPictures = fn(&Path, &mut [PictureWorker], &mut fu::ThreadPool) -> Result<()>;
pub type ReadPairs = fn(&Path, &mut [Draw], &mut fu::ThreadPool) -> Result<()>;
pub type WriteShards = fn(&Folders, &mut fu::ThreadPool) -> Result<(usize, usize)>;

/// How the films of a set are listed and found again among its shards.
#[derive(Clone, Copy)]
pub struct FilmReader {
    /// The dataset as its rows name it.
    pub corpus: &'static str,
    /// The names that the captioned and the uncaptioned shards start with.
    pub subsets: [&'static str; 2],
    pub list: fn(&Path, &mut Films) -> Result<()>,
}

/// The folders that `WriteShards` reads and writes.
pub struct Folders<'paths> {
    /// The dataset's own download.
    pub download: &'paths Path,
    pub output: &'paths Path,
    /// Where Stack Overflow's posts spill until they are paired.
    pub scratch: Option<&'paths Path>,
}

/// What a source says of a picture.
#[derive(Clone)]
pub struct PictureMetadata {
    /// As the source divides the set. Its `test` is kept from training.
    pub split: &'static str,
    /// Which of the gathered sets the picture is from, if the source says.
    pub collection: Option<&'static str>,
    pub license: &'static str,
    /// The classes marked in the picture, as the source names them and in plain words.
    pub labels: BTreeSet<(&'static str, &'static str)>,
}

pub const LONGEST_SIDE: usize = 1024;
pub const QUALITY: i32 = 90;

/// A picture as it is stored.
pub struct Picture {
    /// The SHA-256 of the stored JPEG, which names its member.
    pub key: [u8; 32],
    /// Names the source's file as it was before it was encoded again, as `source` does too.
    pub item: Uuid,
    pub jpeg: Vec<u8>,
    pub original: [usize; 2],
    pub stored: [usize; 2],
    pub metadata: PictureMetadata,
}

/// What one worker owns while it packs pictures: its coder, the pictures it kept, and its counts.
pub struct PictureWorker {
    shaper: Shaper,
    pub pictures: Vec<Picture>,
    pub offered: usize,
    pub refused: usize,
    /// Bytes of the files offered.
    pub read: u64,
    /// The files of the last pictures kept, back to back, until they are hashed together.
    files: Vec<u8>,
    file_ends: Vec<usize>,
}

/// Pictures a worker hashes together, one lane each.
const PICTURES_HASHED_AT_ONCE: usize = 16;

/// What every picture of a worker uses again.
struct Shaper {
    decoder: Decompressor,
    resizer: Resizer,
    encoder: Compressor,
    decoded: Vec<u8>,
    resized: Vec<u8>,
}

pub fn image<Pixels>(pixels: Pixels, [width, height]: [usize; 2]) -> Image<Pixels> {
    Image { pixels, width, pitch: 3 * width, height, format: PixelFormat::RGB }
}

fn resizable(pixels: &mut [u8], [width, height]: [usize; 2]) -> Result<images::Image<'_>> {
    Ok(images::Image::from_slice_u8(u32::try_from(width)?, u32::try_from(height)?, pixels, PixelType::U8x3)?)
}

impl Shaper {
    fn new() -> Result<Self> {
        let mut encoder = Compressor::new()?;
        encoder.set_quality(QUALITY)?;
        encoder.set_subsamp(Subsamp::Sub2x2)?;
        let (decoder, resizer) = (Decompressor::new()?, Resizer::new());
        Ok(Self { decoder, resizer, encoder, decoded: Vec::new(), resized: Vec::new() })
    }

    /// The picture as it is stored, with its width and height before and after.
    fn shape(&mut self, file: &[u8]) -> Result<(Vec<u8>, [usize; 2], [usize; 2])> {
        let header = match self.decoder.read_header(file) {
            Ok(header) => header,
            // TurboJPEG keeps the failed marker in the handle and fails every later header with it.
            Err(error) => {
                self.decoder = Decompressor::new()?;
                return Err(error.into());
            }
        };
        let original = [header.width, header.height];
        self.decoded.resize(3 * header.width * header.height, 0);
        if let Err(error) = self.decoder.decompress(file, image(self.decoded.as_mut_slice(), original)) {
            self.decoder = Decompressor::new()?;
            return Err(error.into());
        }
        let longest = header.width.max(header.height);
        if longest <= LONGEST_SIDE {
            let jpeg = self.encoder.compress_to_vec(image(self.decoded.as_slice(), original))?;
            return Ok((jpeg, original, original));
        }
        let stored = original.map(|side| ((side * LONGEST_SIDE + longest / 2) / longest).max(1));
        self.resized.resize(3 * stored[0] * stored[1], 0);
        let source = resizable(&mut self.decoded, original)?;
        self.resizer.resize(&source, &mut resizable(&mut self.resized, stored)?, None)?;
        let jpeg = self.encoder.compress_to_vec(image(self.resized.as_slice(), stored))?;
        Ok((jpeg, original, stored))
    }
}

impl PictureWorker {
    pub fn new() -> Result<Self> {
        let (files, file_ends) = (Vec::new(), Vec::new());
        Ok(Self { shaper: Shaper::new()?, pictures: Vec::new(), offered: 0, refused: 0, read: 0, files, file_ends })
    }

    /// Names the pictures kept since the last call: `item` by the SHA-256 of the file, and `key`
    /// by that of the JPEG stored.
    pub fn name_kept(&mut self) -> Result<()> {
        let starts = std::iter::once(0).chain(self.file_ends.iter().copied());
        let files: Vec<&[u8]> = starts.zip(&self.file_ends).map(|(start, &end)| &self.files[start..end]).collect();
        let kept = self.pictures.len() - files.len();
        let jpegs: Vec<&[u8]> = self.pictures[kept..].iter().map(|picture| picture.jpeg.as_slice()).collect();
        let (mut items, mut keys) = (Vec::with_capacity(files.len()), Vec::with_capacity(files.len()));
        sha256_many(&files, &mut items)?;
        sha256_many(&jpegs, &mut keys)?;
        for ((picture, item), key) in self.pictures[kept..].iter_mut().zip(&items).zip(keys) {
            (picture.item, picture.key) = (uuid("file", &[item]), key);
        }
        self.files.clear();
        self.file_ends.clear();
        Ok(())
    }

    /// Keeps the picture, unless it does not decode; it is named once enough are kept to hash.
    pub fn offer(&mut self, file: &[u8], metadata: PictureMetadata) -> Result<()> {
        self.offered += 1;
        self.read += file.len() as u64;
        match self.shaper.shape(file) {
            Ok((jpeg, original, stored)) => {
                self.pictures.push(Picture { key: [0; 32], item: [0; 16], jpeg, original, stored, metadata });
                self.files.extend_from_slice(file);
                self.file_ends.push(self.files.len());
                if self.file_ends.len() == PICTURES_HASHED_AT_ONCE {
                    self.name_kept()?;
                }
            }
            Err(_) => self.refused += 1,
        }
        Ok(())
    }
}

/// What a text says of a span of a film.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Role {
    Caption,
    Grounding,
}

pub struct Span {
    pub seconds: Range<f64>,
    pub role: Role,
    pub text: Range<usize>,
}

/// Where the bytes of a film are, by paths in the arena.
pub enum Location {
    File(Range<usize>),
    /// A member that an archive stores whole, and where its bytes lie in the archive.
    Member {
        archive: Range<usize>,
        bytes: Range<u64>,
    },
}

pub struct Film {
    pub location: Location,
    pub video_id: Range<usize>,
    pub category: Range<usize>,
    pub spans: Range<usize>,
    /// Why the source leaves the film out, if it does.
    pub left_out: Option<&'static str>,
}

/// The films of a dataset, with every path, name and span text in one arena.
#[derive(Default)]
pub struct Films {
    pub texts: String,
    pub spans: Vec<Span>,
    pub listed: Vec<Film>,
}

impl Films {
    pub fn add_text(&mut self, text: &str) -> Range<usize> {
        let start = self.texts.len();
        self.texts.push_str(text);
        start..self.texts.len()
    }

    pub fn text(&self, range: &Range<usize>) -> &str {
        &self.texts[range.clone()]
    }

    pub fn push(&mut self, location: Location, video_id: &str, category: &str) {
        let (video_id, category) = (self.add_text(video_id), self.add_text(category));
        let spans = self.spans.len()..self.spans.len();
        self.listed.push(Film { location, video_id, category, spans, left_out: None });
    }

    /// Lists a film kept as a file of its own, by its absolute path.
    pub fn file(&mut self, path: &Path, video_id: &str, category: &str) -> Result<()> {
        let path = self.add_text(path.to_str().with_context(|| format!("{} is not UTF-8", path.display()))?);
        self.push(Location::File(path), video_id, category);
        Ok(())
    }

    /// Lists a film stored whole at `bytes` of the archive at the absolute `archive`.
    pub fn member(&mut self, archive: &Path, bytes: Range<u64>, video_id: &str, category: &str) -> Result<()> {
        let archive = self.add_text(archive.to_str().with_context(|| format!("{} is not UTF-8", archive.display()))?);
        self.push(Location::Member { archive, bytes }, video_id, category);
        Ok(())
    }

    /// Adds a span to the last film listed, unless its text is empty.
    pub fn span(&mut self, role: Role, seconds: Range<f64>, text: &str) {
        if text.is_empty() {
            return;
        }
        let text = self.add_text(text);
        self.spans.push(Span { seconds, role, text });
        self.listed.last_mut().expect("a span follows its film").spans.end = self.spans.len();
    }

    /// Adds a span over the whole of the last film listed.
    pub fn whole(&mut self, role: Role, text: &str) {
        self.span(role, 0.0..f64::INFINITY, text);
    }

    /// Leaves out, for `reason`, the films listed from `first` on that no caption describes.
    pub fn leave_out_uncaptioned(&mut self, first: usize, reason: &'static str) {
        let Self { spans, listed, .. } = self;
        for film in &mut listed[first..] {
            if !spans[film.spans.clone()].iter().any(|span| span.role == Role::Caption) {
                film.left_out = Some(reason);
            }
        }
    }

    pub fn count(&self) -> usize {
        self.listed.len()
    }
}

/// The paths under `folder` that match `pattern`, in order, of which there must be one.
pub fn glob_paths(folder: &Path, pattern: &str) -> Result<Vec<PathBuf>> {
    let pattern = folder.join(pattern);
    let paths = glob::glob(pattern.to_str().context("the glob is not UTF-8")?)?.collect::<Result<Vec<_>, _>>()?;
    ensure!(!paths.is_empty(), "nothing matches {}", pattern.display());
    Ok(paths)
}

pub fn file_name(path: &Path) -> Result<&str> {
    path.file_name().and_then(|name| name.to_str()).with_context(|| format!("{} has no UTF-8 name", path.display()))
}

pub fn file_stem(path: &Path) -> Result<&str> {
    path.file_stem().and_then(|stem| stem.to_str()).with_context(|| format!("{} has no UTF-8 name", path.display()))
}

pub fn parent_name(path: &Path) -> Result<&str> {
    path.parent().map_or(Ok(""), file_name)
}

pub fn csv_column(headers: &csv::StringRecord, name: &str) -> Result<usize> {
    let mut headers = headers.iter().map(|header| header.trim_start_matches('\u{feff}'));
    headers.position(|header| header == name).with_context(|| format!("no column {name}"))
}

/// What is read before its lines are offered together.
pub const LINES_BLOCK: u64 = 16 << 20;

/// The batches of some columns of a Parquet file, or of all.
pub fn batches(path: &Path, columns: &[&str]) -> Result<impl Iterator<Item = Result<RecordBatch>> + use<>> {
    let builder =
        ParquetRecordBatchReaderBuilder::try_new(File::open(path)?).with_context(|| path.display().to_string())?;
    let mask = match columns {
        [] => ProjectionMask::all(),
        columns => ProjectionMask::columns(builder.parquet_schema(), columns.iter().copied()),
    };
    Ok(builder.with_projection(mask).with_batch_size(8192).build()?.map(|batch| Ok(batch?)))
}

pub fn strings(batch: &RecordBatch, name: &str) -> Result<LargeStringArray> {
    let column = batch.column_by_name(name).with_context(|| format!("no column {name}"))?;
    Ok(cast(column, &DataType::LargeUtf8)?.as_string::<i64>().clone())
}

/// Both columns of every row of the Parquet files.
pub fn offer_columns(
    folder: &Path,
    pattern: &str,
    [anchor, positive]: [&str; 2],
    draws: &mut [Draw],
    pool: &mut fu::ThreadPool,
) -> Result<()> {
    let files = glob_paths(folder, pattern)?;
    try_fold(pool, files.len(), draws, |draw, at| {
        for batch in batches(&files[at], &[anchor, positive])? {
            let batch = batch?;
            let (anchors, positives) = (strings(&batch, anchor)?, strings(&batch, positive)?);
            draw.offer(anchors.iter().zip(positives.iter()).filter_map(|(anchor, positive)| anchor.zip(positive)));
        }
        Ok(())
    })
}

/// Calls `visit` with blocks of whole lines, read into one buffer that every block uses again.
pub fn for_each_block(mut lines: impl BufRead, mut visit: impl FnMut(&str) -> Result<()>) -> Result<()> {
    let mut block = Vec::new();
    loop {
        block.clear();
        lines.by_ref().take(LINES_BLOCK).read_to_end(&mut block)?;
        lines.read_until(b'\n', &mut block)?;
        if block.is_empty() {
            return Ok(());
        }
        visit(str::from_utf8(&block)?)?;
    }
}

/// The rows in a group of a set without lists of passages.
pub const PAIRS_IN_GROUP: usize = 4_000;
pub const SEED: u64 = 20_261_227;
/// Shorter texts, in characters, say too little to be told apart.
pub const SHORTEST: usize = 12;

/// A drawn pair, its texts side by side in the draw's arena.
pub struct Pair {
    /// Orders the draw, so it is random by content and equal pairs are neighbours.
    pub rank: u64,
    pub anchor_start: u64,
    pub positive_start: u64,
    pub end: u64,
}

/// What a draw keeps: its pairs and the arena of texts they point into.
#[derive(Default)]
pub struct Kept {
    pub pairs: Vec<Pair>,
    pub texts: String,
}

/// What one worker keeps of a random draw of distinct pairs, never much more than its first `limit`
/// by rank. The draw's first `limit` are among those of the workers, whatever pairs each was
/// offered, so the workers' draws merge into the same pairs in any order.
pub struct Draw {
    pub limit: usize,
    /// The ranks that are kept. Pairs from the end on are of another part, or not among this
    /// worker's first `limit`.
    pub start: u64,
    pub end: u64,
    pub kept: Kept,
    pub offered: usize,
    pub refused: usize,
}

/// The rank of a text that follows texts of the given rank, so that a pair's rank goes on from its
/// anchor's.
pub fn rank_after(rank: u64, text: &str) -> u64 {
    sz::hash_with_seed(text, rank)
}

pub fn rank(texts: &[&str]) -> u64 {
    texts.iter().fold(SEED, |rank, text| rank_after(rank, text))
}

impl Kept {
    pub fn anchor(&self, pair: &Pair) -> &str {
        &self.texts[pair.anchor_start as usize..pair.positive_start as usize]
    }

    pub fn positive(&self, pair: &Pair) -> &str {
        &self.texts[pair.positive_start as usize..pair.end as usize]
    }

    pub fn keep_first(&mut self, limit: usize) {
        self.pairs.sort_unstable_by_key(|pair| pair.rank);
        self.pairs.dedup_by_key(|pair| pair.rank);
        self.pairs.truncate(limit);
    }

    /// Copies the texts of the pairs into an arena of their size, which replaces the old one; a
    /// spare kept for the next trim would stay resident at the most the old one ever held.
    pub fn compact(&mut self) {
        let mut compacted =
            String::with_capacity(self.pairs.iter().map(|pair| (pair.end - pair.anchor_start) as usize).sum());
        for pair in &mut self.pairs {
            let (start, anchor) = (compacted.len() as u64, pair.positive_start - pair.anchor_start);
            compacted.push_str(&self.texts[pair.anchor_start as usize..pair.end as usize]);
            *pair = Pair {
                rank: pair.rank,
                anchor_start: start,
                positive_start: start + anchor,
                end: compacted.len() as u64,
            };
        }
        self.texts = compacted;
    }

    /// Moves the pairs of another draw behind these, with their texts.
    pub fn append(&mut self, other: Kept) {
        let base = self.texts.len() as u64;
        self.texts.push_str(&other.texts);
        self.pairs.extend(other.pairs.iter().map(|pair| Pair {
            rank: pair.rank,
            anchor_start: base + pair.anchor_start,
            positive_start: base + pair.positive_start,
            end: base + pair.end,
        }));
    }
}

impl Draw {
    /// One of several equal parts of all ranks, for a set that does not fit in memory at once.
    pub fn new(limit: usize, part: u64, parts: u64) -> Self {
        let width = u64::MAX / parts;
        let end = if part + 1 == parts { u64::MAX } else { (part + 1) * width };
        Self { limit, start: part * width, end, kept: Kept::default(), offered: 0, refused: 0 }
    }

    /// Keeps the pairs that may still be drawn, without the ones that are too short or hold one
    /// text twice.
    pub fn offer<Text: AsRef<str>>(&mut self, pairs: impl Iterator<Item = (Text, Text)>) {
        let kept = &mut self.kept;
        for (anchor, positive) in pairs {
            let (anchor, positive) = (anchor.as_ref().trim(), positive.as_ref().trim());
            self.offered += 1;
            if anchor == positive || [anchor, positive].iter().any(|text| text.chars().nth(SHORTEST - 1).is_none()) {
                self.refused += 1;
                continue;
            }
            let rank = rank(&[anchor, positive]);
            if (self.start..self.end).contains(&rank) {
                let anchor_start = kept.texts.len() as u64;
                kept.texts.extend([anchor, positive]);
                let (positive_start, end) = (anchor_start + anchor.len() as u64, kept.texts.len() as u64);
                kept.pairs.push(Pair { rank, anchor_start, positive_start, end });
            }
        }
        if kept.pairs.len() / 2 > self.limit {
            kept.keep_first(self.limit);
            kept.compact();
            if let Some(last) = kept.pairs.get(self.limit - 1) {
                self.end = last.rank;
            }
        }
    }

    /// The first `limit` pairs by rank of all the workers' draws; their texts stay where they are,
    /// as a copy would only double what is held.
    pub fn finish(draws: Vec<Draw>) -> Kept {
        let limit = draws.first().map_or(usize::MAX, |draw| draw.limit);
        let texts = String::with_capacity(draws.iter().map(|draw| draw.kept.texts.len()).sum());
        let mut kept = Kept { pairs: Vec::new(), texts };
        draws.into_iter().for_each(|draw| kept.append(draw.kept));
        kept.keep_first(limit);
        kept
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_draw_does_not_depend_on_the_order_or_the_workers_and_holds_no_pair_twice() {
        let texts: Vec<(String, String)> =
            (0..100).map(|at| (format!("question number {at}"), format!("the answer to it, {at}"))).collect();
        // Each worker trims its draw past twice the limit, and the merge keeps the first by rank.
        let drawn = |order: &mut dyn Iterator<Item = usize>, workers: usize| {
            let mut draws: Vec<Draw> = (0..workers).map(|_| Draw::new(10, 0, 1)).collect();
            for (turn, at) in order.enumerate() {
                draws[turn % workers].offer([(texts[at].0.as_str(), texts[at].1.as_str())].into_iter());
            }
            let kept = Draw::finish(draws);
            let pairs = kept.pairs.iter().map(|pair| (kept.anchor(pair).to_string(), kept.positive(pair).to_string()));
            pairs.collect::<Vec<_>>()
        };
        let forward = drawn(&mut (0..100), 1);
        assert_eq!(forward.len(), 10);
        for (anchor, positive) in &forward {
            assert_eq!(anchor.strip_prefix("question number "), positive.strip_prefix("the answer to it, "));
        }
        assert_eq!(forward, drawn(&mut (0..100).rev().chain(0..100), 1));
        assert_eq!(forward, drawn(&mut (0..100).rev().chain(0..100), 3));
    }

    #[test]
    fn parts_hold_every_pair_once() {
        let texts: Vec<String> = (0..100).map(|at| format!("sentence number {at}")).collect();
        let parts = (0..3).flat_map(|part| {
            let mut draw = Draw::new(usize::MAX, part, 3);
            draw.offer(texts.iter().chain(&texts).map(|text| (text.as_str(), "the same answer")));
            Draw::finish(vec![draw]).pairs
        });
        let ranks: Vec<u64> = parts.map(|pair| pair.rank).collect();
        assert_eq!(ranks.len(), 100);
        assert!(ranks.is_sorted());
    }

    #[test]
    fn a_text_paired_with_itself_is_refused() {
        let mut draw = Draw::new(10, 0, 1);
        draw.offer([("the same sentence", " the same sentence ")].into_iter());
        assert_eq!((draw.refused, Draw::finish(vec![draw]).pairs.len()), (1, 0));
    }
}
