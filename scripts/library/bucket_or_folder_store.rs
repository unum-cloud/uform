//! Where shards are read and replaced: a bucket, or a folder and a second one for the results.
//!
//! File: scripts/library/bucket_or_folder_store.rs
//! Author: Ash Vardanian
//! Date: December 27, 2026

use std::fs::{self, File};
use std::ops::Range;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, ensure};
use aws_sdk_s3::Client;
use aws_sdk_s3::config::BehaviorVersion;
use aws_sdk_s3::primitives::ByteStream;
use aws_sdk_s3::types::{ChecksumAlgorithm, ChecksumMode, ChecksumType, CompletedMultipartUpload, CompletedPart};
use bytes::Bytes;
use futures::future::try_join_all;
use memmap2::Mmap;
use parquet::errors::{ParquetError, Result as ParquetResult};
use parquet::file::reader::{ChunkReader, Length};
use stringzilla::Sha256;
use tokio::runtime::Runtime;

/// S3 copies no part smaller than this, except the last.
const SMALLEST_PART: u64 = 5 << 20;
const PART_LIMIT: u64 = 5 << 30;

#[derive(Clone, Debug)]
pub struct Object {
    pub key: String,
    pub size: u64,
    /// Empty in a folder.
    pub etag: String,
}

/// What the store says about an object it has just taken.
pub struct Stored {
    pub etag: String,
    /// Of the whole object: SHA-256 where it was sent whole, CRC-64/NVME where a part of it was
    /// copied.
    pub checksum: String,
    pub size: u64,
    /// How much of it left this machine.
    pub sent: u64,
}

pub enum Store {
    Folder { input: PathBuf, output: PathBuf },
    Bucket { client: Client, name: String, runtime: Runtime },
}

/// Ranges of one object, at their places in it.
#[derive(Clone)]
pub struct Pieces {
    pub size: u64,
    pub parts: Vec<(u64, Bytes)>,
}

impl Pieces {
    fn find(&self, start: u64, length: usize) -> ParquetResult<Bytes> {
        let holds = |(at, part): &&(u64, Bytes)| *at <= start && start + length as u64 <= at + part.len() as u64;
        let (at, part) = self
            .parts
            .iter()
            .find(holds)
            .ok_or_else(|| ParquetError::General(format!("bytes {start} and on were not fetched")))?;
        Ok(part.slice((start - at) as usize..))
    }
}

impl Length for Pieces {
    fn len(&self) -> u64 {
        self.size
    }
}

impl ChunkReader for Pieces {
    type T = std::io::Cursor<Bytes>;

    fn get_read(&self, start: u64) -> ParquetResult<Self::T> {
        // One byte at least: the piece that ends at `start` holds none of it.
        Ok(std::io::Cursor::new(self.find(start, 1)?))
    }

    fn get_bytes(&self, start: u64, length: usize) -> ParquetResult<Bytes> {
        Ok(self.find(start, length)?.slice(..length))
    }
}

/// Maps the file; nobody else may write to it.
pub fn map(path: &Path) -> Result<Bytes> {
    let file = File::open(path)?;
    Ok(if file.metadata()?.len() == 0 { Bytes::new() } else { Bytes::from_owner(unsafe { Mmap::map(&file)? }) })
}

/// Writes the file whole or not at all.
pub fn write_whole(path: &Path, bytes: &[u8]) -> Result<()> {
    fs::create_dir_all(path.parent().context("no folder")?)?;
    let partial = path.with_extension("partial");
    fs::write(&partial, bytes)?;
    Ok(fs::rename(&partial, path)?)
}

fn base64(bytes: &[u8]) -> String {
    const DIGITS: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut text = String::new();
    for three in bytes.chunks(3) {
        let bits = three.iter().chain(&[0, 0]).take(3).fold(0usize, |bits, &byte| bits << 8 | byte as usize);
        text.extend((0..4).map(|at| if at <= three.len() { DIGITS[bits >> (18 - 6 * at) & 63] as char } else { '=' }));
    }
    text
}

impl Store {
    pub fn bucket(name: String, region: String) -> Result<Self> {
        let runtime = tokio::runtime::Builder::new_multi_thread().enable_all().worker_threads(8).build()?;
        let region = aws_config::Region::new(region);
        let config = runtime.block_on(aws_config::defaults(BehaviorVersion::latest()).region(region).load());
        Ok(Store::Bucket { client: Client::new(&config), name, runtime })
    }

    /// The store as a pass leaves it, which in a folder is only what was written.
    pub fn written(self) -> Self {
        match self {
            Store::Folder { output, .. } => Store::Folder { input: output.clone(), output },
            bucket => bucket,
        }
    }

    /// Every object under the prefix.
    pub fn list(&self, prefix: &str) -> Result<Vec<Object>> {
        let mut objects = Vec::new();
        match self {
            Store::Folder { input, .. } => {
                let mut folders = vec![input.clone()];
                while let Some(folder) = folders.pop() {
                    for entry in fs::read_dir(folder)? {
                        let path = entry?.path();
                        let key = path.strip_prefix(input)?.to_str().context("a name is not text")?.to_string();
                        if path.is_dir() {
                            folders.push(path);
                        } else if key.starts_with(prefix) {
                            objects.push(Object { key, size: path.metadata()?.len(), etag: String::new() });
                        }
                    }
                }
            }
            Store::Bucket { client, name, runtime } => runtime.block_on(async {
                let mut pages = client.list_objects_v2().bucket(name).prefix(prefix).into_paginator().send();
                while let Some(page) = pages.next().await {
                    for object in page?.contents() {
                        objects.push(Object {
                            key: object.key().context("no key")?.into(),
                            size: object.size().context("no size")? as u64,
                            etag: object.e_tag().context("no ETag")?.into(),
                        });
                    }
                }
                anyhow::Ok(())
            })?,
        }
        objects.sort_by(|one, other| one.key.cmp(&other.key));
        Ok(objects)
    }

    pub fn find(&self, key: &str) -> Result<Option<Object>> {
        Ok(match self {
            Store::Folder { .. } => self.list(key)?.into_iter().find(|object| object.key == key),
            Store::Bucket { client, name, runtime } => {
                match runtime.block_on(client.head_object().bucket(name).key(key).send()) {
                    Ok(head) => Some(Object {
                        key: key.into(),
                        size: head.content_length().context("no size")? as u64,
                        etag: head.e_tag().context("no ETag")?.into(),
                    }),
                    Err(error) if error.as_service_error().is_some_and(|error| error.is_not_found()) => None,
                    Err(error) => return Err(error.into()),
                }
            }
        })
    }

    pub fn read(&self, object: &Object, ranges: &[Range<u64>]) -> Result<Pieces> {
        let parts = match self {
            Store::Folder { input, .. } => vec![(0, map(&input.join(&object.key))?)],
            Store::Bucket { client, name, runtime } => {
                let get = |range: Range<u64>| {
                    let get = client.get_object().bucket(name).key(&object.key).if_match(&object.etag);
                    let get = get.range(format!("bytes={}-{}", range.start, range.end - 1));
                    async move {
                        let bytes = get.send().await?.body.collect().await?.into_bytes();
                        ensure!(bytes.len() as u64 == range.end - range.start, "a read of {range:?} is short");
                        anyhow::Ok((range.start, bytes))
                    }
                };
                runtime.block_on(try_join_all(ranges.iter().cloned().map(get)))?
            }
        };
        Ok(Pieces { size: object.size, parts })
    }

    /// Stores the bytes under the key, over the given object and no other.
    pub fn put(&self, key: &str, bytes: Bytes, replaced: Option<&Object>) -> Result<Stored> {
        let digest = Sha256::hash(&bytes);
        let checksum = base64(digest.as_ref());
        let size = bytes.len() as u64;
        match self {
            Store::Folder { output, .. } => {
                write_whole(&output.join(key), &bytes)?;
                Ok(Stored { etag: String::new(), checksum, size, sent: size })
            }
            Store::Bucket { client, name, runtime } => {
                let put = client.put_object().bucket(name).key(key).checksum_sha256(&checksum);
                let put = match replaced {
                    Some(object) => put.if_match(&object.etag),
                    None => put.if_none_match("*"),
                };
                let done = runtime.block_on(put.body(ByteStream::from(bytes)).send())?;
                Ok(Stored { etag: done.e_tag().context("no ETag")?.into(), checksum, size, sent: size })
            }
        }
    }

    /// Replaces the object with its first `body` bytes and a new tail.
    pub fn extend(&self, object: &Object, body: u64, tail: Bytes) -> Result<Stored> {
        let (client, name, runtime) = match self {
            Store::Bucket { client, name, runtime } if body >= SMALLEST_PART => (client, name, runtime),
            _ => {
                let old = self.read(object, std::slice::from_ref(&(0..body)))?.get_bytes(0, body as usize)?;
                return self.put(&object.key, [old, tail].concat().into(), Some(object));
            }
        };
        ensure!(body <= PART_LIMIT, "{} is too long to copy in one part", object.key);
        runtime.block_on(async {
            let upload = client
                .create_multipart_upload()
                .bucket(name)
                .key(&object.key)
                .checksum_algorithm(ChecksumAlgorithm::Crc64Nvme)
                .checksum_type(ChecksumType::FullObject)
                .send()
                .await?;
            let id = upload.upload_id().context("no upload")?;
            let finish = async {
                let sent = tail.len() as u64;
                let copy = client
                    .upload_part_copy()
                    .bucket(name)
                    .key(&object.key)
                    .upload_id(id)
                    .part_number(1)
                    .copy_source(format!("{name}/{}", object.key))
                    .copy_source_if_match(&object.etag)
                    .copy_source_range(format!("bytes=0-{}", body - 1))
                    .send();
                let end = client
                    .upload_part()
                    .bucket(name)
                    .key(&object.key)
                    .upload_id(id)
                    .part_number(2)
                    .checksum_algorithm(ChecksumAlgorithm::Crc64Nvme)
                    .body(ByteStream::from(tail))
                    .send();
                let (copy, end) = futures::join!(copy, end);
                let copied = copy?.copy_part_result().and_then(|part| part.e_tag().map(String::from));
                let ended = end?.e_tag().map(String::from);
                let part = |number, etag| CompletedPart::builder().part_number(number).set_e_tag(etag).build();
                let parts = CompletedMultipartUpload::builder().parts(part(1, copied)).parts(part(2, ended)).build();
                let done = client
                    .complete_multipart_upload()
                    .bucket(name)
                    .key(&object.key)
                    .upload_id(id)
                    .if_match(&object.etag)
                    .multipart_upload(parts)
                    .send()
                    .await?;
                anyhow::Ok(Stored {
                    etag: done.e_tag().context("no ETag")?.into(),
                    checksum: done.checksum_crc64_nvme().context("no checksum")?.into(),
                    size: body + sent,
                    sent,
                })
            };
            let done = finish.await;
            if done.is_err() {
                // An open upload holds its parts, and is billed for them, until it is closed
                client.abort_multipart_upload().bucket(name).key(&object.key).upload_id(id).send().await.ok();
            }
            done
        })
    }

    /// Whether the store holds the object just as it answered, and it ends with these bytes.
    pub fn verify(&self, key: &str, stored: &Stored, end: &[u8]) -> Result<()> {
        let object = match self {
            Store::Folder { output, .. } => {
                let bytes = map(&output.join(key))?;
                ensure!(bytes.len() as u64 == stored.size && bytes.ends_with(end), "{key} was not written as made");
                return Ok(());
            }
            Store::Bucket { client, name, runtime } => {
                let head = client.head_object().bucket(name).key(key).checksum_mode(ChecksumMode::Enabled).send();
                let head = runtime.block_on(head)?;
                let checksum = head.checksum_sha256().or(head.checksum_crc64_nvme()).unwrap_or_default();
                ensure!(checksum == stored.checksum, "{key} has the checksum {checksum}, not {}", stored.checksum);
                Object {
                    key: key.into(),
                    size: head.content_length().unwrap_or_default() as u64,
                    etag: head.e_tag().unwrap_or_default().into(),
                }
            }
        };
        ensure!(object.etag == stored.etag && object.size == stored.size, "{key} is not the object that was written");
        let start = object.size - end.len() as u64;
        let read = self.read(&object, std::slice::from_ref(&(start..object.size)))?.get_bytes(start, end.len())?;
        ensure!(read == end, "{key} does not end as it was made");
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn a_read_starts_in_the_piece_that_holds_its_first_byte() {
        let parts = vec![(0, bytes::Bytes::from_static(b"ab")), (2, bytes::Bytes::from_static(b"cd"))];
        let read = parquet::file::reader::ChunkReader::get_read(&super::Pieces { size: 4, parts }, 2).unwrap();
        assert_eq!(&read.into_inner()[..], b"cd");
    }

    #[test]
    fn base64_pads() {
        assert_eq!(
            ["", "f", "fo", "foo", "foob"].map(|text| super::base64(text.as_bytes())).join(" "),
            " Zg== Zm8= Zm9v Zm9vYg=="
        );
    }
}
