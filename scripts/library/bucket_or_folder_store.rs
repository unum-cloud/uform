//! Where shards are read and replaced: a bucket, or a folder and a second one for the results.
//!
//! File: scripts/library/bucket_or_folder_store.rs
//! Author: Ash Vardanian
//! Date: December 27, 2026

use std::collections::HashMap;
use std::fs::{self, File, OpenOptions};
use std::io::{Read, Seek, SeekFrom, Write};
use std::ops::{Range, RangeInclusive};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::SystemTime;

use anyhow::{Context, Result, bail, ensure};
use aws_sdk_s3::Client;
use aws_sdk_s3::config::BehaviorVersion;
use aws_sdk_s3::error::DisplayErrorContext;
use aws_sdk_s3::primitives::ByteStream;
use aws_sdk_s3::types::{ChecksumAlgorithm, ChecksumMode, ChecksumType, CompletedMultipartUpload, CompletedPart};
use bytes::Bytes;
use clap::Args;
use futures::{StreamExt, TryStreamExt, stream};
use memmap2::Mmap;
use parquet::arrow::arrow_reader::{ArrowReaderMetadata, ArrowReaderOptions};
use parquet::errors::{ParquetError, Result as ParquetResult};
use parquet::file::metadata::ParquetMetaDataReader;
use parquet::file::reader::{ChunkReader, Length};
use stringzilla::Sha256;
use tokio::runtime::Runtime;

use crate::library::worker_pools_and_footprint::Footprint;

/// S3 copies no part smaller than this, except the last.
const SMALLEST_PART: u64 = 5 << 20;
/// The most S3 takes in one PutObject, and in one copied part.
const PART_LIMIT: u64 = 5 << 30;
/// S3 throttles a shard of thousands of row groups when all its chunks are asked for at once, so
/// the callers of a store share this many requests under way, each with one at least.
const REQUESTS_AT_ONCE: usize = 32;
/// The longest part of an object that `put` sends in parts.
const PUT_PART: usize = 512 << 20;

#[derive(Clone, Debug)]
pub struct Object {
    pub key: String,
    pub size: u64,
    /// Empty in a folder.
    pub etag: String,
    /// When a folder's file was last written, as its listing found it, which `delete` checks; none
    /// in a bucket, whose ETag does that.
    pub modified: Option<SystemTime>,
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

#[derive(Clone)]
pub enum Store {
    Folder {
        input: PathBuf,
        output: PathBuf,
    },
    /// `requests` is how many this copy of the store has under way at once.
    Bucket {
        client: Client,
        name: String,
        runtime: Arc<Runtime>,
        requests: usize,
    },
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

/// The SHA-256 of an object written whole, as S3 and the journals give it.
pub fn checksum_of(bytes: &[u8]) -> String {
    aws_smithy_types::base64::encode(Sha256::hash(bytes))
}

/// Writes the file whole or not at all.
pub fn write_whole(path: &Path, bytes: &[u8]) -> Result<()> {
    fs::create_dir_all(path.parent().context("no folder")?)?;
    let partial = path.with_added_extension("partial");
    fs::write(&partial, bytes)?;
    Ok(fs::rename(&partial, path)?)
}

/// Writes the object under `key` as a multipart upload with a CRC64-NVME of the whole, over the
/// given object and no other, and gives its ETag and checksum. Where the caller knows the checksum,
/// S3 replaces nothing unless the parts have it. `parts` sends the parts under the upload's ID; an
/// upload that fails is aborted, and the error says when even that fails.
async fn upload(
    client: &Client,
    name: &str,
    key: &str,
    replaced: Option<&Object>,
    checksum: Option<&str>,
    parts: impl AsyncFnOnce(&str) -> Result<Vec<CompletedPart>>,
) -> Result<(String, String)> {
    let upload = client
        .create_multipart_upload()
        .bucket(name)
        .key(key)
        .checksum_algorithm(ChecksumAlgorithm::Crc64Nvme)
        .checksum_type(ChecksumType::FullObject)
        .send()
        .await?;
    let id = upload.upload_id().context("no upload")?;
    let done = async {
        let parts = CompletedMultipartUpload::builder().set_parts(Some(parts(id).await?)).build();
        let complete = client.complete_multipart_upload().bucket(name).key(key).upload_id(id).multipart_upload(parts);
        let complete = complete.checksum_type(ChecksumType::FullObject);
        let complete = complete.set_checksum_crc64_nvme(checksum.map(String::from));
        let complete = match replaced {
            Some(object) => complete.if_match(&object.etag),
            None => complete.if_none_match("*"),
        };
        let done = complete.send().await?;
        let checksum = done.checksum_crc64_nvme().context("no checksum")?;
        anyhow::Ok((done.e_tag().context("no ETag")?.to_string(), checksum.to_string()))
    };
    match done.await {
        Ok(done) => Ok(done),
        // An open upload holds its parts, and is billed for them, until it is closed
        Err(error) => match client.abort_multipart_upload().bucket(name).key(key).upload_id(id).send().await {
            Ok(_) => Err(error),
            Err(abort) => Err(error.context(format!(
                "upload {id} of {key} was not aborted and may linger: {}",
                DisplayErrorContext(&abort)
            ))),
        },
    }
}

/// Writes the bytes as `upload` does, in parts of this length, a few of them at once.
async fn upload_in_parts(
    client: &Client,
    name: &str,
    key: &str,
    replaced: Option<&Object>,
    bytes: &Bytes,
    part_length: usize,
    requests: usize,
) -> Result<(String, String)> {
    let checksum = crc_fast::checksum(crc_fast::CrcAlgorithm::Crc64Nvme, bytes);
    let checksum = aws_smithy_types::base64::encode(checksum.to_be_bytes());
    let send = async |id: &str| {
        let part = |(at, chunk): (usize, Bytes)| async move {
            let number = i32::try_from(at + 1)?;
            let part = client.upload_part().bucket(name).key(key).upload_id(id).part_number(number);
            let part = part.checksum_algorithm(ChecksumAlgorithm::Crc64Nvme).body(ByteStream::from(chunk));
            let etag = part.send().await?.e_tag().map(String::from);
            anyhow::Ok(CompletedPart::builder().part_number(number).set_e_tag(etag).build())
        };
        let chunks = bytes.chunks(part_length).map(|chunk| bytes.slice_ref(chunk));
        stream::iter(chunks.enumerate().map(part)).buffered(requests).try_collect().await
    };
    let (etag, stored) = upload(client, name, key, replaced, Some(&checksum), send).await?;
    ensure!(stored == checksum, "{key} has the checksum {stored}, not {checksum}");
    Ok((etag, checksum))
}

impl Store {
    pub fn bucket(name: String, region: String) -> Result<Self> {
        let runtime = tokio::runtime::Builder::new_multi_thread().enable_all().worker_threads(8).build()?;
        let region = aws_config::Region::new(region);
        let config = runtime.block_on(aws_config::defaults(BehaviorVersion::latest()).region(region).load());
        Ok(Store::Bucket { client: Client::new(&config), name, runtime: runtime.into(), requests: REQUESTS_AT_ONCE })
    }

    /// The same store for one of so many callers at once, each with its share of the requests, and
    /// at least one, so that more callers than requests raise their number.
    pub fn shared_by(&self, callers: usize) -> Self {
        let mut shared = self.clone();
        if let Store::Bucket { requests, .. } = &mut shared {
            *requests = (REQUESTS_AT_ONCE / callers).max(1);
        }
        shared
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
                            let metadata = path.metadata()?;
                            let modified = Some(metadata.modified()?);
                            objects.push(Object { key, size: metadata.len(), etag: String::new(), modified });
                        }
                    }
                }
            }
            Store::Bucket { client, name, runtime, .. } => runtime.block_on(async {
                let mut pages = client.list_objects_v2().bucket(name).prefix(prefix).into_paginator().send();
                while let Some(page) = pages.next().await {
                    for object in page?.contents() {
                        objects.push(Object {
                            key: object.key().context("no key")?.into(),
                            size: u64::try_from(object.size().context("no size")?)?,
                            etag: object.e_tag().context("no ETag")?.into(),
                            modified: None,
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
            Store::Bucket { client, name, runtime, .. } => {
                match runtime.block_on(client.head_object().bucket(name).key(key).send()) {
                    Ok(head) => Some(Object {
                        key: key.into(),
                        size: u64::try_from(head.content_length().context("no size")?)?,
                        etag: head.e_tag().context("no ETag")?.into(),
                        modified: None,
                    }),
                    Err(error) if error.as_service_error().is_some_and(|error| error.is_not_found()) => None,
                    Err(error) => return Err(error.into()),
                }
            }
        })
    }

    /// The ranges of the object, counted as read in `footprint`.
    pub fn read(&self, object: &Object, ranges: &[Range<u64>], footprint: &mut Footprint) -> Result<Pieces> {
        let parts = match self {
            Store::Folder { input, .. } => vec![(0, map(&input.join(&object.key))?)],
            Store::Bucket { client, name, runtime, requests } => {
                let get = |range: Range<u64>| {
                    let get = client.get_object().bucket(name).key(&object.key).if_match(&object.etag);
                    let get = get.range(format!("bytes={}-{}", range.start, range.end - 1));
                    async move {
                        // `collect` would hold the body in pieces beside the whole
                        let mut body = get.send().await?.body;
                        let mut bytes = Vec::with_capacity(usize::try_from(range.end - range.start)?);
                        while let Some(piece) = body.try_next().await? {
                            bytes.extend_from_slice(&piece);
                        }
                        ensure!(bytes.len() as u64 == range.end - range.start, "a read of {range:?} is short");
                        anyhow::Ok((range.start, bytes.into()))
                    }
                };
                runtime.block_on(stream::iter(ranges.iter().cloned().map(get)).buffered(*requests).try_collect())?
            }
        };
        footprint.read += ranges.iter().map(|range| range.end - range.start).sum::<u64>();
        Ok(Pieces { size: object.size, parts })
    }

    /// Stores the bytes under the key, over the given object and no other.
    pub fn put(&self, key: &str, bytes: Bytes, replaced: Option<&Object>, footprint: &mut Footprint) -> Result<Stored> {
        let size = bytes.len() as u64;
        let stored = match self {
            Store::Folder { output, .. } => {
                // As `If-None-Match: *` does in a bucket, though not at once with the write.
                let path = output.join(key);
                ensure!(replaced.is_some() || !path.try_exists()?, "{key} is already in {}", output.display());
                write_whole(&path, &bytes)?;
                Stored { etag: String::new(), checksum: checksum_of(&bytes), size, sent: size }
            }
            Store::Bucket { client, name, runtime, requests } if size > PART_LIMIT => {
                let sent = upload_in_parts(client, name, key, replaced, &bytes, PUT_PART, *requests);
                let (etag, checksum) = runtime.block_on(sent)?;
                Stored { etag, checksum, size, sent: size }
            }
            Store::Bucket { client, name, runtime, .. } => {
                let checksum = checksum_of(&bytes);
                let put = client.put_object().bucket(name).key(key).checksum_sha256(&checksum);
                let put = match replaced {
                    Some(object) => put.if_match(&object.etag),
                    None => put.if_none_match("*"),
                };
                let done = runtime.block_on(put.body(ByteStream::from(bytes)).send())?;
                Stored { etag: done.e_tag().context("no ETag")?.into(), checksum, size, sent: size }
            }
        };
        footprint.written += stored.sent;
        Ok(stored)
    }

    /// Replaces the object with its first `body` bytes and a new tail.
    pub fn extend(&self, object: &Object, body: u64, tail: Bytes, footprint: &mut Footprint) -> Result<Stored> {
        let (client, name, runtime) = match self {
            Store::Bucket { client, name, runtime, .. } if body >= SMALLEST_PART => (client, name, runtime),
            _ => {
                let old = self.read(object, std::slice::from_ref(&(0..body)), footprint)?;
                let old = old.get_bytes(0, usize::try_from(body)?)?;
                return self.put(&object.key, [old, tail].concat().into(), Some(object), footprint);
            }
        };
        ensure!(body <= PART_LIMIT, "{} is too long to copy in one part", object.key);
        let sent = tail.len() as u64;
        let send = async |id: &str| {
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
            anyhow::Ok(vec![part(1, copied), part(2, ended)])
        };
        let (etag, checksum) = runtime.block_on(upload(client, name, &object.key, Some(object), None, send))?;
        footprint.written += sent;
        Ok(Stored { etag, checksum, size: body + sent, sent })
    }

    /// Removes the object from the results, from a bucket only while it is the one given.
    pub fn delete(&self, object: &Object) -> Result<()> {
        match self {
            Store::Folder { output, .. } => {
                let path = output.join(&object.key);
                let metadata = path.metadata()?;
                let is_same = metadata.len() == object.size && object.modified == Some(metadata.modified()?);
                ensure!(is_same, "{} changed since it was found", object.key);
                Ok(fs::remove_file(path)?)
            }
            Store::Bucket { client, name, runtime, .. } => {
                let delete = client.delete_object().bucket(name).key(&object.key).if_match(&object.etag);
                runtime.block_on(delete.send())?;
                Ok(())
            }
        }
    }

    /// Whether the store holds the object just as it answered, and it ends with these bytes.
    pub fn verify(&self, key: &str, stored: &Stored, end: &[u8], footprint: &mut Footprint) -> Result<()> {
        let object = match self {
            Store::Folder { output, .. } => {
                let bytes = map(&output.join(key))?;
                ensure!(bytes.len() as u64 == stored.size && bytes.ends_with(end), "{key} was not written as made");
                return Ok(());
            }
            Store::Bucket { client, name, runtime, .. } => {
                let head = client.head_object().bucket(name).key(key).checksum_mode(ChecksumMode::Enabled).send();
                let head = runtime.block_on(head)?;
                let checksum = head.checksum_sha256().or(head.checksum_crc64_nvme()).unwrap_or_default();
                ensure!(checksum == stored.checksum, "{key} has the checksum {checksum}, not {}", stored.checksum);
                Object {
                    key: key.into(),
                    size: u64::try_from(head.content_length().context("no size")?)?,
                    etag: head.e_tag().context("no ETag")?.into(),
                    modified: None,
                }
            }
        };
        ensure!(object.etag == stored.etag && object.size == stored.size, "{key} is not the object that was written");
        let start =
            object.size.checked_sub(end.len() as u64).with_context(|| format!("{key} is shorter than its end"))?;
        let read = self.read(&object, std::slice::from_ref(&(start..object.size)), footprint)?;
        let read = read.get_bytes(start, end.len())?;
        ensure!(read == end, "{key} does not end as it was made");
        Ok(())
    }
}

/// Read first from the end of a Parquet file for its footer; a longer footer is read again. A
/// replaced object is read back as far.
pub const FOOTER: u64 = 1 << 20;
/// The journal of a state folder, whose finished objects a rerun skips.
pub const JOURNAL: &str = "journal.tsv";
/// Where the shards of a pass are read and replaced: a bucket, or a folder and a second one.
#[derive(Args)]
pub struct StoreOptions {
    /// The bucket whose shards are replaced in place.
    #[arg(long, conflicts_with = "input")]
    pub bucket: Option<String>,
    #[arg(long, default_value = "eu-north-1")]
    pub region: String,
    /// A folder laid out like the bucket, which is only read.
    #[arg(long, requires = "output")]
    pub input: Option<PathBuf>,
    /// Where the shards of `--input` are written.
    #[arg(long)]
    pub output: Option<PathBuf>,
}

impl StoreOptions {
    pub fn open(&self) -> Result<Store> {
        match (&self.bucket, &self.input, &self.output) {
            (Some(name), None, None) => Store::bucket(name.clone(), self.region.clone()),
            (None, Some(input), Some(output)) => Ok(Store::Folder { input: input.clone(), output: output.clone() }),
            _ => bail!("give a bucket, or an input and an output folder"),
        }
    }
}

/// Whether the store replaces what it reads, as a bucket does: only then does a line of the journal
/// still tell what its object holds, by its ETag in a bucket and by its key in one folder.
pub fn replaces_in_place(store: &Store) -> bool {
    match store {
        Store::Bucket { .. } => true,
        Store::Folder { input, output } => input == output,
    }
}

/// Appends the lines to a journal in one write and keeps them there before anything follows.
pub fn append_lines(file: &mut File, text: &str) -> Result<()> {
    if text.is_empty() {
        return Ok(());
    }
    file.write_all(text.as_bytes())?;
    Ok(file.sync_data()?)
}

/// Opens a file of lines to append to, without the last line if a stopped run left it unfinished.
pub fn open_lines(path: &Path) -> Result<File> {
    let mut file = OpenOptions::new().create(true).read(true).append(true).open(path)?;
    let size = file.metadata()?.len();
    let start = size.saturating_sub(64 << 10);
    let mut end = Vec::new();
    file.seek(SeekFrom::Start(start))?;
    file.read_to_end(&mut end)?;
    if !end.is_empty() && !end.ends_with(b"\n") {
        let kept = end.iter().rposition(|&byte| byte == b'\n').map_or(0, |at| at + 1);
        ensure!(kept > 0 || start == 0, "{} ends in a line too long to be one of its own", path.display());
        file.set_len(start + kept as u64)?;
    }
    Ok(file)
}

/// The lines that one verb keeps in its journal: how many fields each holds, and which holds the
/// new ETag. The key of the object is the second.
pub struct Journal {
    pub verb: &'static str,
    pub fields: RangeInclusive<usize>,
    pub etag: usize,
}

/// The ETag that each object finished before has, by its key. Refuses a journal with a line that is
/// not one of this verb's, as another verb's in the same state folder.
pub fn read_finished(path: &Path, journal: &Journal) -> Result<HashMap<String, String>> {
    let text = if path.exists() { fs::read_to_string(path)? } else { String::new() };
    let mut finished = HashMap::new();
    for (at, line) in text.lines().enumerate() {
        let count = line.split('\t').count();
        let mut fields = line.split('\t');
        match (fields.nth(1), fields.nth(journal.etag - 2)) {
            (Some(key), Some(etag)) if journal.fields.contains(&count) => finished.insert(key.into(), etag.into()),
            _ => bail!(
                "line {} of {} has {count} fields, as no journal of `{}` does; give each verb its own state folder",
                at + 1,
                path.display(),
                journal.verb
            ),
        };
    }
    Ok(finished)
}

/// The footer of a Parquet object, read through `read` from its end: `first` bytes, then as many as
/// a longer footer needs. Returns the pieces read, the footer, and where the footer starts.
pub fn read_footer(
    object: &Object,
    first: u64,
    mut read: impl FnMut(Range<u64>) -> Result<Pieces>,
) -> Result<(Pieces, ArrowReaderMetadata, u64)> {
    ensure!(object.size >= 12, "it is no Parquet file");
    let mut length = first.min(object.size);
    loop {
        let pieces = read(object.size - length..object.size)?;
        let end = pieces.get_bytes(object.size - 8, 8)?;
        let footer = u64::from(u32::from_le_bytes(end[..4].try_into()?)) + 8;
        ensure!(&end[4..] == b"PAR1" && footer <= object.size, "it is no Parquet file");
        if footer > length {
            length = footer;
            continue;
        }
        let options = ArrowReaderOptions::new().with_encoding_stats_as_mask(false);
        let metadata = ParquetMetaDataReader::new()
            .with_metadata_options(Some(options.metadata_options().clone()))
            .parse_and_finish(&pieces)?;
        let metadata = ArrowReaderMetadata::try_new(metadata.into(), options)?;
        return Ok((pieces, metadata, object.size - footer));
    }
}

#[cfg(test)]
mod tests {
    use aws_sdk_s3::Client;
    use aws_sdk_s3::config::{BehaviorVersion, Credentials, Region};
    use aws_smithy_http_client::test_util::infallible_client_fn;
    use bytes::Bytes;

    /// A bucket that takes any part, and an upload only under the checksum given, as one of the
    /// whole object, and with its three parts in order.
    fn client_expecting(checksum: &'static str) -> Client {
        let http = infallible_client_fn(move |request| {
            let (query, headers) = (request.uri().query().unwrap_or_default(), request.headers());
            let header = |name| headers.get(name).and_then(|given| given.to_str().ok());
            let body = std::str::from_utf8(request.body().bytes().unwrap_or_default()).unwrap_or_default();
            let numbers: Vec<&str> =
                body.split("<PartNumber>").skip(1).filter_map(|part| part.split('<').next()).collect();
            let is_whole = header("x-amz-checksum-type") == Some("FULL_OBJECT")
                && header("x-amz-checksum-crc64nvme") == Some(checksum)
                && numbers == ["1", "2", "3"]
                && body.matches("<ETag>&quot;part&quot;</ETag>").count() == 3;
            let answer = http::Response::builder();
            match request.method().as_str() {
                "PUT" => answer.header("ETag", "\"part\"").body(String::new()),
                "POST" if query.starts_with("uploads") => answer.body(
                    "<InitiateMultipartUploadResult><UploadId>1</UploadId></InitiateMultipartUploadResult>".into(),
                ),
                "POST" if is_whole => answer.body(format!(
                    "<CompleteMultipartUploadResult><ETag>whole</ETag><ChecksumCRC64NVME>{checksum}\
                     </ChecksumCRC64NVME></CompleteMultipartUploadResult>"
                )),
                "POST" => answer.status(400).body("<Error><Code>BadDigest</Code></Error>".into()),
                _ => answer.status(204).body(String::new()),
            }
            .unwrap()
        });
        let config = aws_sdk_s3::Config::builder()
            .behavior_version(BehaviorVersion::latest())
            .region(Region::new("eu-north-1"))
            .credentials_provider(Credentials::new("key", "secret", None, None, "test"))
            .http_client(http);
        Client::from_conf(config.build())
    }

    #[test]
    fn an_upload_in_parts_replaces_nothing_unless_s3_has_the_checksum_computed_here() {
        let runtime = tokio::runtime::Builder::new_multi_thread().enable_all().build().unwrap();
        let upload = |checksum: &'static str| {
            let (client, bytes) = (client_expecting(checksum), Bytes::from_static(b"123456789"));
            runtime.block_on(super::upload_in_parts(&client, "bucket", "key", None, &bytes, 4, 2))
        };
        // The check value that the catalogue of checksums gives for CRC-64/NVME
        assert_eq!(upload("rosUhgp5mIg=").unwrap().1, "rosUhgp5mIg=");
        assert!(upload("AAAAAAAAAAA=").is_err());

        let store = super::Store::Bucket {
            client: client_expecting(""),
            name: "bucket".into(),
            runtime: runtime.into(),
            requests: super::REQUESTS_AT_ONCE,
        };
        let shares = [1, 5, 100].map(|callers| match store.shared_by(callers) {
            super::Store::Bucket { requests, .. } => requests,
            super::Store::Folder { .. } => 0,
        });
        assert_eq!(shares, [32, 6, 1]);
    }

    #[test]
    fn a_folder_puts_a_new_object_only_where_none_is() {
        let folder = tempfile::tempdir().unwrap();
        let store = super::Store::Folder { input: folder.path().into(), output: folder.path().into() };
        let mut footprint = crate::library::worker_pools_and_footprint::Footprint::start();
        let put = |bytes: &'static [u8], replaced, footprint: &mut _| {
            store.put("set/all-00000.parquet", bytes::Bytes::from_static(bytes), replaced, footprint)
        };
        put(b"old", None, &mut footprint).unwrap();
        assert!(put(b"new", None, &mut footprint).is_err());
        let old = store.find("set/all-00000.parquet").unwrap().unwrap();
        put(b"newer", Some(&old), &mut footprint).unwrap();
        assert_eq!(&super::map(&folder.path().join("set/all-00000.parquet")).unwrap()[..], b"newer");
        assert_eq!(footprint.written, 8);
    }

    #[test]
    fn a_folder_deletes_a_file_only_as_it_was_found() {
        let folder = tempfile::tempdir().unwrap();
        let store = super::Store::Folder { input: folder.path().into(), output: folder.path().into() };
        let (key, mut footprint) =
            ("set/all-00000.parquet", crate::library::worker_pools_and_footprint::Footprint::start());
        store.put(key, bytes::Bytes::from_static(b"old"), None, &mut footprint).unwrap();
        let found = store.find(key).unwrap().unwrap();
        store.put(key, bytes::Bytes::from_static(b"replaced"), Some(&found), &mut footprint).unwrap();
        assert!(store.delete(&found).is_err());
        store.delete(&store.find(key).unwrap().unwrap()).unwrap();
        assert!(store.find(key).unwrap().is_none());
    }

    #[test]
    fn a_read_starts_in_the_piece_that_holds_its_first_byte() {
        let parts = vec![(0, bytes::Bytes::from_static(b"ab")), (2, bytes::Bytes::from_static(b"cd"))];
        let read = parquet::file::reader::ChunkReader::get_read(&super::Pieces { size: 4, parts }, 2).unwrap();
        assert_eq!(&read.into_inner()[..], b"cd");
    }
}
