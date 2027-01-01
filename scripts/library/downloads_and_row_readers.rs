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
use std::num::NonZeroUsize;
use std::ops::{Range, RangeInclusive};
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
use turbojpeg::{
    Colorspace, Compressor, DecompressHeader, Decompressor, Image, PixelFormat, ScalingFactor, Subsamp, Transform,
};

use crate::library::parquet_and_tar_shards::write_hex;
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
    /// One file at each address that `list` reads out of the dataset's download. Each is read as
    /// far as `detail` reaches into it, on at most `connections_per_host` connections to one host,
    /// and lands in the archives of `fetched` in that download, beside a table of what arrived.
    AddressList { list: ListAddressedFiles, detail: WantedDetail, connections_per_host: NonZeroUsize },
}

pub type ListAddressedFiles = fn(&Path, &mut AddressedFiles) -> Result<()>;

/// What a file holds, told by its first bytes.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum MediaKind {
    Picture,
    Film,
    Recording,
}

impl MediaKind {
    /// The kind of a file by the signature it starts with, if it is one that is fetched.
    pub fn of(head: &[u8]) -> Option<Self> {
        let is_at = |place: usize, signature: &[u8]| head.get(place..).is_some_and(|rest| rest.starts_with(signature));
        let is_picture = is_at(0, &[0xFF, 0xD8, 0xFF]) || is_at(0, b"\x89PNG") || is_at(0, b"GIF8");
        let is_riff = is_at(0, b"RIFF");
        // An MP3 starts with a tag or with the eleven set bits that open a frame.
        let is_mp3 =
            is_at(0, b"ID3") || matches!(head, [0xFF, second, ..] if second & 0xE0 == 0xE0 && second & 0x06 != 0);
        // An Ogg file that opens with a Theora header is a film, and any other a recording.
        let is_ogg_film = is_at(0, b"OggS") && is_at(28, b"\x80theora");
        let is_film = is_at(0, &[0x1A, 0x45, 0xDF, 0xA3]) || is_at(4, b"ftyp") || (is_riff && is_at(8, b"AVI "));
        if is_picture || (is_riff && is_at(8, b"WEBP")) {
            Some(Self::Picture)
        } else if is_film || is_ogg_film {
            Some(Self::Film)
        } else if is_at(0, b"OggS") || is_at(0, b"fLaC") || (is_riff && is_at(8, b"WAVE")) || is_mp3 {
            Some(Self::Recording)
        } else {
            None
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::Picture => "picture",
            Self::Film => "film",
            Self::Recording => "recording",
        }
    }
}

/// The most of a file that is fetched and stored.
#[derive(Clone, Copy)]
pub struct WantedDetail {
    /// Of a picture; of a film, the frame of the rendering its host is asked for.
    pub pixels: usize,
    /// Of a film or a recording; infinite where the whole is wanted.
    pub seconds: f64,
    /// Of one file: a read that would pass them is refused and counted.
    pub bytes: usize,
}

/// A file that a dataset lists by its address, under the name that its rows are found by.
pub struct AddressedFile {
    pub address: Range<usize>,
    pub name: Range<usize>,
}

/// The addressed files of a dataset, every address and name in one arena.
#[derive(Default)]
pub struct AddressedFiles {
    pub texts: String,
    pub listed: Vec<AddressedFile>,
}

impl AddressedFiles {
    pub fn text(&self, range: &Range<usize>) -> &str {
        &self.texts[range.clone()]
    }

    pub fn push(&mut self, address: &str, name: &str) {
        let start = self.texts.len();
        self.texts.extend([address, name]);
        let middle = start + address.len();
        self.listed.push(AddressedFile { address: start..middle, name: middle..self.texts.len() });
    }
}

/// The file of a download that names its addresses, where a dataset is given them as a table.
pub const ADDRESS_TABLE: &str = "addresses.parquet";

/// Lists every row of the download's address table by its `address`, under its `name`.
pub fn list_address_table(download: &Path, files: &mut AddressedFiles) -> Result<()> {
    for batch in batches(&download.join(ADDRESS_TABLE), &["name", "address"])? {
        let batch = batch?;
        let (names, addresses) = (strings(&batch, "name")?, strings(&batch, "address")?);
        let named = names.iter().zip(addresses.iter()).filter_map(|(name, address)| name.zip(address));
        named.for_each(|(name, address)| files.push(address, name));
    }
    Ok(())
}

/// Lists every address in a column of the download's files that match `pattern`, each under the
/// SHA-256 of the address, since the list names no picture and an archive's member takes no name of
/// over 100 bytes.
pub fn list_unnamed_addresses(download: &Path, pattern: &str, column: &str, files: &mut AddressedFiles) -> Result<()> {
    let mut name = [0; 64];
    for path in glob_paths(download, pattern)? {
        for batch in batches(&path, &[column])? {
            for address in strings(&batch?, column)?.iter().flatten() {
                write_hex(&sz::SHA256::hash(address.as_bytes()), &mut name);
                files.push(address, str::from_utf8(&name)?);
            }
        }
    }
    Ok(())
}

/// What the first bytes of a file say of a JPEG.
pub enum JpegHeader {
    Frame(JpegFrame),
    /// A JPEG whose frame header has not arrived.
    Unfinished,
    NoJpeg,
}

pub struct JpegFrame {
    pub width: usize,
    pub height: usize,
    pub components: usize,
    /// `SOF0`, which with one scan is what the loader's GPU path decodes.
    pub is_baseline: bool,
    pub is_progressive: bool,
    /// Where the first scan's header starts.
    first_scan: usize,
}

/// A scan whose end has arrived.
pub struct JpegScan {
    /// The places of its components among the frame's, one bit each.
    component_bits: u8,
    pub coefficients: RangeInclusive<usize>,
    /// It brings its coefficients for the first time, and refines none.
    pub is_first_pass: bool,
    /// Where the next marker starts.
    pub end: usize,
}

const START_OF_IMAGE: [u8; 2] = [0xFF, 0xD8];
const START_OF_SCAN: u8 = 0xDA;

/// The marker at a place and the end of its segment, if the four bytes that say so have arrived.
fn segment_at(file: &[u8], at: usize) -> Option<(u8, usize)> {
    let &[0xFF, marker, high, low] = file.get(at..at + 4)?.as_array()? else { return None };
    Some((marker, at + 2 + usize::from(u16::from_be_bytes([high, low]))))
}

impl JpegFrame {
    pub fn read(head: &[u8]) -> JpegHeader {
        if !head.starts_with(&START_OF_IMAGE) {
            return JpegHeader::NoJpeg;
        }
        let (mut at, mut frame) = (START_OF_IMAGE.len(), None);
        while let Some((marker, end)) = segment_at(head, at) {
            if marker == START_OF_SCAN {
                let first_scan = at;
                return frame.map_or(JpegHeader::NoJpeg, |frame| JpegHeader::Frame(JpegFrame { first_scan, ..frame }));
            }
            // The frame headers, but for the tables and the arithmetic conditioning among them.
            let is_frame = matches!(marker, 0xC0..=0xCF) && ![0xC4, 0xC8, 0xCC].contains(&marker);
            if let (true, Some(&[_, height_high, height_low, width_high, width_low, components, ..])) =
                (is_frame, head.get(at + 4..end))
            {
                frame = Some(JpegFrame {
                    width: usize::from(u16::from_be_bytes([width_high, width_low])),
                    height: usize::from(u16::from_be_bytes([height_high, height_low])),
                    components: usize::from(components).min(4),
                    is_baseline: marker == 0xC0,
                    is_progressive: matches!(marker, 0xC2 | 0xCA),
                    first_scan: 0,
                });
            }
            at = end;
        }
        JpegHeader::Unfinished
    }

    /// The scans that `head` holds whole, in order.
    pub fn finished_scans<'head>(&self, head: &'head [u8]) -> impl Iterator<Item = JpegScan> + 'head {
        let mut at = self.first_scan;
        std::iter::from_fn(move || {
            let header = head.get(at + 4..)?;
            let count = usize::from(*header.first()?);
            let &[first, last, approximation] = header.get(1 + 2 * count..4 + 2 * count)?.as_array()?;
            let ids = header[1..1 + 2 * count].iter().step_by(2);
            let component_bits = ids.fold(0, |bits, &id| bits | 1 << (usize::from(id).saturating_sub(1) & 3));
            let data = at + 8 + 2 * count;
            // Inside a scan, `FF` is followed by a zero or a restart; anything else is a marker.
            let is_marker = |pair: &[u8]| pair[0] == 0xFF && pair[1] != 0 && !(0xD0..=0xD7).contains(&pair[1]);
            let end = data + head.get(data..)?.windows(2).position(is_marker)?;
            // Skips the tables between scans, up to the next scan's header.
            at = end;
            while let Some((marker, next)) = segment_at(head, at) {
                if marker == START_OF_SCAN {
                    break;
                }
                at = next;
            }
            let coefficients = usize::from(first)..=usize::from(last).min(63);
            Some(JpegScan { component_bits, coefficients, is_first_pass: approximation >> 4 == 0, end })
        })
    }

    /// Whether a whole file is one baseline scan, which is stored as it arrived.
    pub fn is_one_baseline_scan(file: &[u8]) -> bool {
        let JpegHeader::Frame(frame) = Self::read(file) else { return false };
        frame.is_baseline && frame.finished_scans(file).take(2).count() == 1
    }
}

impl JpegScan {
    pub fn components(&self) -> impl Iterator<Item = usize> {
        let bits = self.component_bits;
        (0..4).filter(move |place| bits >> place & 1 == 1)
    }
}

/// The folder that a repository of the hub is fetched into.
pub fn repository_folder(repository: &str) -> String {
    repository.replace('/', "--")
}

impl Dataset {
    /// The dataset's own folder in `downloads`, named after it where its first source names none.
    pub fn download_folder(&self, downloads: &Path) -> PathBuf {
        match self.sources.first() {
            Some(Source::Hub { repository, .. }) => downloads.join(repository_folder(repository)),
            Some(Source::Address { folder, .. }) => downloads.join(folder),
            Some(Source::AddressList { .. }) | None => downloads.join(self.name),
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
    /// Where the file was fetched from, if it was fetched by itself, in the worker's `texts`.
    pub address: Option<Range<usize>>,
    /// The text the source gives the picture, if it gives one, in the worker's `texts`.
    pub caption: Option<Range<usize>>,
    /// The SHA-256 the source publishes of the whole file, which names the picture where only a
    /// head of it was fetched.
    pub published_sha256: Option<[u8; 32]>,
}

pub const QUALITY: i32 = 90;
/// The pixels of the largest picture a worker decodes, 8,192 a side: a larger buffer is refused.
const MOST_DECODED_PIXELS: usize = 1 << 26;
/// The scales a JPEG decodes at, smallest first.
const DECODE_SCALES: [ScalingFactor; 4] =
    [ScalingFactor::ONE_EIGHTH, ScalingFactor::ONE_QUARTER, ScalingFactor::ONE_HALF, ScalingFactor::ONE];

/// How a picture's file became the stored one.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum StoredCase {
    /// The bytes as they arrived.
    Arrived,
    /// The same coefficients in one sequential scan.
    Recoded,
    /// Decoded, shrunk to the pixels wanted and encoded.
    Shrunk,
    /// Decoded and encoded at its own size, since the loader's GPU path refuses the file.
    Encoded,
}

/// A picture as it is stored.
pub struct Picture {
    /// The SHA-256 of the stored JPEG, which names its member.
    pub key: [u8; 32],
    /// Names the source's file as it was before it was encoded again, as `source` does too.
    pub item: Uuid,
    pub jpeg: Vec<u8>,
    pub original: [usize; 2],
    pub stored: [usize; 2],
    pub case: StoredCase,
    pub metadata: PictureMetadata,
}

/// What one worker owns while it packs pictures: its coder, the pictures it kept, and its counts.
pub struct PictureWorker {
    shaper: Shaper,
    pub pictures: Vec<Picture>,
    /// Every address and caption of the pictures kept, each once.
    pub texts: String,
    pub offered: usize,
    pub refused: usize,
    /// Of the refused, the files that are no JPEG: PNG, WebP, GIF, and any other.
    pub refused_formats: [usize; 4],
    /// Pictures left out because their shape is not the one their source names.
    pub misshapen: usize,
    /// Bytes of the files offered.
    pub read: u64,
    /// The files of the last pictures kept, back to back, until they are hashed together.
    files: Vec<u8>,
    file_ends: Vec<usize>,
}

/// Pictures a worker hashes together, one lane each.
const PICTURES_HASHED_AT_ONCE: usize = 16;

/// A file as it is stored, with its width and height before and after.
struct Shaped {
    jpeg: Vec<u8>,
    original: [usize; 2],
    stored: [usize; 2],
    case: StoredCase,
}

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

/// The width and height of the same shape that hold at most `pixels`.
fn shrunk_to(original: [usize; 2], pixels: usize) -> [usize; 2] {
    let scale = (pixels as f64 / original.iter().product::<usize>() as f64).sqrt().min(1.0);
    original.map(|side| ((side as f64 * scale).floor() as usize).max(1))
}

/// Whether the loader's nvJPEG path takes the coefficients of a file of this header, once they
/// stand in one sequential scan.
fn has_loadable_coefficients(header: &DecompressHeader) -> bool {
    let layout =
        matches!(header.subsamp, Subsamp::None | Subsamp::Sub2x1 | Subsamp::Sub1x2 | Subsamp::Sub2x2 | Subsamp::Gray);
    let colors = matches!(header.colorspace, Colorspace::YCbCr | Colorspace::Gray);
    layout && colors && !header.is_arithmetic && !header.is_lossless
}

impl Shaper {
    fn new() -> Result<Self> {
        let mut encoder = Compressor::new()?;
        encoder.set_quality(QUALITY)?;
        encoder.set_subsamp(Subsamp::Sub2x2)?;
        let (decoder, resizer) = (Decompressor::new()?, Resizer::new());
        Ok(Self { decoder, resizer, encoder, decoded: Vec::new(), resized: Vec::new() })
    }

    /// The picture in at most `pixels`, as it is stored.
    fn shape(&mut self, file: &[u8], pixels: usize) -> Result<Shaped> {
        let header = match self.decoder.read_header(file) {
            Ok(header) => header,
            // TurboJPEG keeps the failed marker in the handle and fails every later header with it.
            Err(error) => {
                self.decoder = Decompressor::new()?;
                return Err(error.into());
            }
        };
        let original = [header.width, header.height];
        let stored = shrunk_to(original, pixels);
        let extent_at = |scale: ScalingFactor| [header.scaled(scale).width, header.scaled(scale).height];
        let covers = |scale: &ScalingFactor| extent_at(*scale).iter().zip(&stored).all(|(side, kept)| side >= kept);
        // A lossless JPEG decodes at its own size alone.
        let scales = if header.is_lossless { &DECODE_SCALES[3..] } else { &DECODE_SCALES[..] };
        let scale = scales.iter().copied().find(covers).unwrap_or(ScalingFactor::ONE);
        let decoded = extent_at(scale);
        ensure!(
            decoded.iter().product::<usize>() <= MOST_DECODED_PIXELS,
            "{} by {} pixels to decode",
            decoded[0],
            decoded[1]
        );
        self.decoder.set_scaling_factor(scale)?;
        self.decoded.resize(3 * decoded[0] * decoded[1], 0);
        if let Err(error) = self.decoder.decompress(file, image(self.decoded.as_mut_slice(), decoded)) {
            self.decoder = Decompressor::new()?;
            return Err(error.into());
        }
        if stored == original && has_loadable_coefficients(&header) {
            if JpegFrame::is_one_baseline_scan(file) {
                return Ok(Shaped { jpeg: file.to_vec(), original, stored, case: StoredCase::Arrived });
            }
            // A file that does not recode is encoded below instead.
            if let Ok(sequential) = turbojpeg::transform(&Transform::default(), file) {
                return Ok(Shaped { jpeg: sequential.to_vec(), original, stored, case: StoredCase::Recoded });
            }
        }
        if decoded == stored {
            let jpeg = self.encoder.compress_to_vec(image(self.decoded.as_slice(), stored))?;
            let case = if stored == original { StoredCase::Encoded } else { StoredCase::Shrunk };
            return Ok(Shaped { jpeg, original, stored, case });
        }
        self.resized.resize(3 * stored[0] * stored[1], 0);
        let source = resizable(&mut self.decoded, decoded)?;
        self.resizer.resize(&source, &mut resizable(&mut self.resized, stored)?, None)?;
        let jpeg = self.encoder.compress_to_vec(image(self.resized.as_slice(), stored))?;
        Ok(Shaped { jpeg, original, stored, case: StoredCase::Shrunk })
    }
}

/// Shrinks pictures that hold more pixels than are wanted, for a fetch that keeps no more.
pub struct PictureShrinker(Shaper);

impl PictureShrinker {
    pub fn new() -> Result<Self> {
        Ok(Self(Shaper::new()?))
    }

    /// The JPEG shrunk to at most `pixels` and encoded once, or nothing where it holds no more
    /// than that or does not decode, so that the file is kept as it came.
    pub fn shrink(&mut self, file: &[u8], pixels: usize) -> Option<Vec<u8>> {
        let JpegHeader::Frame(frame) = JpegFrame::read(file) else { return None };
        if frame.width * frame.height <= pixels {
            return None;
        }
        match self.0.shape(file, pixels) {
            Ok(Shaped { jpeg, case: StoredCase::Shrunk, .. }) => Some(jpeg),
            _ => None,
        }
    }
}

impl PictureWorker {
    pub fn new() -> Result<Self> {
        let (files, file_ends) = (Vec::new(), Vec::new());
        Ok(Self {
            shaper: Shaper::new()?,
            pictures: Vec::new(),
            texts: String::new(),
            offered: 0,
            refused: 0,
            refused_formats: [0; 4],
            misshapen: 0,
            read: 0,
            files,
            file_ends,
        })
    }

    /// Keeps a text of the next picture offered, and answers where it lies in `texts`.
    pub fn add_text(&mut self, text: &str) -> Range<usize> {
        let start = self.texts.len();
        self.texts.push_str(text);
        start..self.texts.len()
    }

    /// Names the pictures kept since the last call: `item` by the SHA-256 that the source publishes
    /// of the file, or by that of the file offered, and `key` by that of the JPEG stored.
    pub fn name_kept(&mut self) -> Result<()> {
        let starts = std::iter::once(0).chain(self.file_ends.iter().copied());
        let files: Vec<&[u8]> = starts.zip(&self.file_ends).map(|(start, &end)| &self.files[start..end]).collect();
        let kept = self.pictures.len() - files.len();
        let jpegs: Vec<&[u8]> = self.pictures[kept..].iter().map(|picture| picture.jpeg.as_slice()).collect();
        let (mut items, mut keys) = (Vec::with_capacity(files.len()), Vec::with_capacity(files.len()));
        sha256_many(&files, &mut items)?;
        sha256_many(&jpegs, &mut keys)?;
        for ((picture, item), key) in self.pictures[kept..].iter_mut().zip(&items).zip(keys) {
            let item = picture.metadata.published_sha256.as_ref().unwrap_or(item);
            (picture.item, picture.key) = (uuid("file", &[item]), key);
        }
        self.files.clear();
        self.file_ends.clear();
        Ok(())
    }

    /// Keeps the picture, unless it does not decode; it is named once enough are kept to hash.
    /// A picture is stored in at most `pixels`.
    pub fn offer(&mut self, file: &[u8], pixels: usize, metadata: PictureMetadata) -> Result<()> {
        self.offered += 1;
        self.read += file.len() as u64;
        match self.shaper.shape(file, pixels) {
            Ok(Shaped { jpeg, original, stored, case }) => {
                // A file whose digest its source publishes is not hashed again.
                if metadata.published_sha256.is_none() {
                    self.files.extend_from_slice(file);
                }
                self.pictures.push(Picture { key: [0; 32], item: [0; 16], jpeg, original, stored, case, metadata });
                self.file_ends.push(self.files.len());
                if self.file_ends.len() == PICTURES_HASHED_AT_ONCE {
                    self.name_kept()?;
                }
            }
            Err(_) => {
                self.refused += 1;
                let format =
                    [&b"\x89PNG"[..], b"RIFF", b"GIF8"].iter().position(|signature| file.starts_with(signature));
                if !file.starts_with(&START_OF_IMAGE) {
                    self.refused_formats[format.unwrap_or(3)] += 1;
                }
            }
        }
        Ok(())
    }

    /// Offers a picture, unless its width over its height differs by over 2% from what its source
    /// names: a host answers for a picture it lost with a placeholder of another shape.
    pub fn offer_of_shape(
        &mut self,
        file: &[u8],
        named: [usize; 2],
        pixels: usize,
        metadata: PictureMetadata,
    ) -> Result<()> {
        if let JpegHeader::Frame(frame) = JpegFrame::read(file) {
            let (found, named) =
                (frame.width as f64 / frame.height.max(1) as f64, named[0] as f64 / named[1].max(1) as f64);
            if (found / named - 1.0).abs() > 0.02 {
                self.offered += 1;
                self.misshapen += 1;
                return Ok(());
            }
        }
        self.offer(file, pixels, metadata)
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
    sz::hash(text, rank)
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
