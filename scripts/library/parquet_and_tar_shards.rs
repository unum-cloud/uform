//! The shards of a scan by their dataset, reads that outlive a failure of a mounted bucket, and new
//! shards in the corpus' encoding.
//!
//! File: scripts/library/parquet_and_tar_shards.rs
//! Author: Ash Vardanian
//! Date: December 27, 2026

use std::collections::{BTreeMap, BTreeSet};
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

use anyhow::{Context, Result, ensure};
use arrow::array::{ArrayRef, Int64Array};
use arrow::datatypes::SchemaRef;
use parquet::arrow::ArrowWriter;
use parquet::basic::{Compression, ZstdLevel};
use parquet::file::properties::{EnabledStatistics, WriterProperties};

/// A metadata entry that lists the columns once more, and whose readers trust it over the file.
pub const LISTED_COLUMNS: &str = "huggingface";
const ATTEMPTS: u64 = 5;
/// Of a member's header in a `.tar`, and what its bytes are padded to.
pub const TAR_BLOCK: usize = 512;

pub fn find_shards(root: &Path, patterns: &[String]) -> Result<Vec<PathBuf>> {
    let mut paths = BTreeSet::new();
    for pattern in patterns {
        let pattern = root.join(pattern);
        let before = paths.len();
        for path in glob::glob(pattern.to_str().context("the glob is not UTF-8")?)? {
            paths.insert(path?);
        }
        ensure!(paths.len() > before, "no new shards match {}", pattern.display());
    }
    Ok(paths.into_iter().collect())
}

/// The shards by dataset, which is the first folder under the root, without the datasets that
/// `output` has a list of. Datasets of fewer shards come first, so that their lists are not kept
/// waiting.
pub fn unchecked_datasets(root: &Path, patterns: &[String], output: &Path) -> Result<Vec<(String, Vec<PathBuf>)>> {
    let mut datasets = BTreeMap::<String, Vec<PathBuf>>::new();
    for path in find_shards(root, patterns)? {
        let dataset = path.strip_prefix(root)?.iter().next().and_then(|name| name.to_str());
        datasets.entry(dataset.context("the dataset has no name")?.to_string()).or_default().push(path);
    }
    datasets.retain(|dataset, _| !list_path(output, dataset).exists());
    fs::create_dir_all(output)?;
    let mut datasets: Vec<_> = datasets.into_iter().collect();
    datasets.sort_by_key(|(_, paths)| paths.len());
    Ok(datasets)
}

pub fn list_path(output: &Path, dataset: &str) -> PathBuf {
    output.join(format!("{dataset}.tsv"))
}

/// Runs `read` until it works, for up to seven minutes: a mount may show a replaced object as it
/// was for five.
pub fn retry<T>(path: &Path, mut read: impl FnMut() -> Result<T>) -> Result<T> {
    for attempt in 1..ATTEMPTS {
        match read() {
            Ok(value) => return Ok(value),
            Err(error) => println!("attempt {attempt} on {}: {error:#}", path.display()),
        }
        std::thread::sleep(Duration::from_secs(40 * attempt));
    }
    read().with_context(|| path.display().to_string())
}

/// Makes `<output>/<set>/<release>/train`.
pub fn train_folder(output: &Path, set: &str, release: &str) -> Result<PathBuf> {
    let folder = output.join(set).join(release).join("train");
    fs::create_dir_all(&folder)?;
    Ok(folder)
}

pub fn writer(file: File, schema: SchemaRef, rows_in_group: usize) -> Result<ArrowWriter<File>> {
    Ok(ArrowWriter::try_new(file, schema, Some(properties(rows_in_group)?))?)
}

/// The corpus' encoding: bounds per chunk and no page index, since cuDF fails on a fixed-width
/// binary column that has one.
pub fn properties(rows_in_group: usize) -> Result<WriterProperties> {
    Ok(WriterProperties::builder()
        .set_compression(Compression::ZSTD(ZstdLevel::try_new(3)?))
        .set_max_row_group_row_count(Some(rows_in_group))
        .set_statistics_enabled(EnabledStatistics::Chunk)
        .set_offset_index_disabled(true)
        .build())
}

/// Writes the bytes as twice as many lowercase hexadecimal digits.
pub fn write_hex(bytes: &[u8], out: &mut [u8]) {
    const DIGITS: &[u8; 16] = b"0123456789abcdef";
    for (digits, byte) in out.as_chunks_mut::<2>().0.iter_mut().zip(bytes) {
        *digits = [DIGITS[usize::from(byte >> 4)], DIGITS[usize::from(byte & 15)]];
    }
}

/// Names a member in its ustar or GNU header: the 64 digits of its key, a dot and its extension,
/// with no prefix before them.
pub fn write_name(header: &mut [u8; TAR_BLOCK], key: &[u8; 32], extension: &[u8]) -> Result<()> {
    let mut typed = tar::Header::from_byte_slice(header).clone();
    if let Some(ustar) = typed.as_ustar_mut() {
        ustar.prefix.fill(0);
    }
    let old = typed.as_old_mut();
    ensure!(65 + extension.len() <= old.name.len(), "an extension of {} bytes", extension.len());
    old.name.fill(0);
    write_hex(key, &mut old.name[..64]);
    old.name[64] = b'.';
    old.name[65..65 + extension.len()].copy_from_slice(extension);
    // As GNU tar writes it, which `set_cksum` does not: six digits, a zero byte and a space.
    old.cksum.fill(b' ');
    let sum: u32 = typed.as_bytes().iter().map(|&byte| u32::from(byte)).sum();
    write!(&mut typed.as_old_mut().cksum[..], "{sum:06o}\0 ")?;
    header.copy_from_slice(typed.as_bytes());
    Ok(())
}

/// Writes the `.tar` of a shard, each JPEG under its key, and returns the columns of where each
/// lies there and how long it is.
pub fn write_tar<'jpegs>(
    path: &Path,
    jpegs: impl Iterator<Item = (&'jpegs [u8; 32], &'jpegs [u8])>,
) -> Result<[ArrayRef; 2]> {
    let mut tar = tar::Builder::new(BufWriter::new(File::create_new(path.with_extension("tar"))?));
    let (mut end, mut offsets, mut lengths) = (0, Vec::new(), Vec::new());
    for (key, jpeg) in jpegs {
        let mut header = tar::Header::new_ustar();
        header.set_size(jpeg.len() as u64);
        header.set_mode(0o644);
        write_name(header.as_mut_bytes(), key, b"jpg")?;
        tar.append(&header, jpeg)?;
        offsets.push(i64::try_from(end + TAR_BLOCK)?);
        lengths.push(i64::try_from(jpeg.len())?);
        end += TAR_BLOCK + jpeg.len().next_multiple_of(TAR_BLOCK);
    }
    tar.into_inner()?.flush()?;
    Ok([Arc::new(Int64Array::from(offsets)), Arc::new(Int64Array::from(lengths))])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_renamed_member_keeps_no_prefix_and_its_checksum_holds() {
        let mut header = tar::Header::new_ustar();
        header.set_path(format!("{}picture.jpeg", "folder/".repeat(15))).unwrap();
        header.set_size(0);
        header.set_cksum();
        assert!(header.as_ustar().unwrap().prefix[0] != 0);
        write_name(header.as_mut_bytes(), &[0xab; 32], b"jpg").unwrap();
        let archive = [header.as_bytes().as_slice(), &[0; 2 * TAR_BLOCK]].concat();
        let mut archive = tar::Archive::new(archive.as_slice());
        let member = archive.entries().unwrap().next().unwrap().unwrap();
        assert_eq!(member.path().unwrap().to_str().unwrap(), format!("{}.jpg", "ab".repeat(32)));
    }
}
