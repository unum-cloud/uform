//! PE-Video, the Perception Encoder Video Dataset: stock videos of about 17 s, centred on motion.
//!
//! They show actions of hands, objects, sports, animals and scenery, each with a description of one
//! sentence and a list of keywords. The hub's `facebook/PE-Video` ships them in tar shards as
//! `<id>.mp4` beside `<id>.json`, which holds `description`, `keywords` between commas, the frame
//! rate and statistics of the motion. The extended part, `extended/NNNNNN.tar`, has 95 thousand
//! videos in about 146 GB; the part whose captions people corrected is `train/*.tar`. The release
//! has no split, so every video is packed.
//!
//! Each video is cut at its keyframes into clips of about 10 s, read where it lies in its shard.
//! The set `pe-video` captions the extended part by its descriptions, and `pe-video-human` the
//! other one by the people's captions. The keywords ground both.
//!
//! File: scripts/datasets/pe_video.rs
//! Author: Ash Vardanian
//! Date: December 15, 2026

use std::fs::File;
use std::io::Read;
use std::ops::Range;
use std::path::Path;

use anyhow::{Context, Result};

use crate::library::downloads_and_row_readers::{
    Dataset, FilmReader, Films, Reader, Role, Set, Source, file_stem, glob_paths,
};

pub const DATASET: Dataset = Dataset {
    name: "pe-video",
    sources: &[Source::Hub { repository: "facebook/PE-Video", revision: "main", patterns: &["extended/*", "train/*"] }],
    sets: &[
        Set {
            name: "pe-video",
            folder: "pe-video",
            reader: Reader::Films(FilmReader {
                corpus: "PE-Video",
                subsets: ["captioned", "uncaptioned"],
                list: pe_video_extended,
            }),
        },
        Set {
            name: "pe-video-human",
            folder: "pe-video",
            reader: Reader::Films(FilmReader {
                corpus: "PE-Video",
                subsets: ["human", "human-uncaptioned"],
                list: pe_video_human,
            }),
        },
    ],
};

/// The field of a PE-Video film's JSON that holds its comma-separated keywords.
const PE_VIDEO_KEYWORDS: &str = "keywords";

/// The extended part, `extended/*.tar` of the hub's `facebook/PE-Video`, whose `description`
/// captions each film.
fn pe_video_extended(folder: &Path, films: &mut Films) -> Result<()> {
    pe_video(&folder.join("extended"), "description", films)
}

/// The human part, `train/*.tar`, captioned only by the person's caption: the model's draft it
/// corrected and the `description` stay out, and a film without a human caption is left out.
fn pe_video_human(folder: &Path, films: &mut Films) -> Result<()> {
    let first = films.count();
    pe_video(&folder.join("train"), "human_caption", films)?;
    films.leave_out_uncaptioned(first, "no human caption");
    Ok(())
}

/// Copies JSON from Python's `json.dumps`, with each `NaN`, `Infinity` and `-Infinity` outside a
/// string read as `null`, which a strict parser takes.
fn without_nan(json: &[u8], strict: &mut Vec<u8>) {
    strict.clear();
    let (mut at, mut in_string, mut escaped) = (0, false, false);
    while at < json.len() {
        let byte = json[at];
        if in_string {
            (in_string, escaped) = (escaped || byte != b'"', !escaped && byte == b'\\');
        } else if let Some(token) =
            [&b"NaN"[..], b"Infinity", b"-Infinity"].into_iter().find(|token| json[at..].starts_with(token))
        {
            strict.extend_from_slice(b"null");
            at += token.len();
            continue;
        } else {
            in_string = byte == b'"';
        }
        strict.push(byte);
        at += 1;
    }
}

/// What a PE-Video tar holds under one name: the film's bytes, or its JSON's caption and keywords.
enum Member {
    Film(Range<u64>),
    Texts { caption: Range<usize>, keywords: Range<usize> },
}

fn push(texts: &mut String, text: &str) -> Range<usize> {
    let start = texts.len();
    texts.push_str(text);
    start..texts.len()
}

/// PE-Video: tar shards of `<id>.mp4` and `<id>.json` in any order, whose `caption_field` describes
/// the whole film and whose keywords ground it.
fn pe_video(folder: &Path, caption_field: &str, films: &mut Films) -> Result<()> {
    let (mut texts, mut members, mut metadata, mut strict) = (String::new(), Vec::new(), Vec::new(), Vec::new());
    for archive in glob_paths(folder, "*.tar")? {
        texts.clear();
        members.clear();
        let mut tar = tar::Archive::new(File::open(&archive)?);
        for entry in tar.entries_with_seek()? {
            let mut entry = entry?;
            if !entry.header().entry_type().is_file() {
                continue;
            }
            let (name, is_film) = {
                let path = entry.path()?;
                let is_film = match path.extension().and_then(|extension| extension.to_str()) {
                    Some("mp4") => true,
                    Some("json") => false,
                    _ => continue,
                };
                (push(&mut texts, file_stem(&path)?), is_film)
            };
            let member = if is_film {
                Member::Film(entry.raw_file_position()..entry.raw_file_position() + entry.size())
            } else {
                metadata.clear();
                entry.read_to_end(&mut metadata)?;
                without_nan(&metadata, &mut strict);
                let fields: serde_json::Value = serde_json::from_slice(&strict)
                    .with_context(|| format!("{}.json in {}", &texts[name.clone()], archive.display()))?;
                let [caption, keywords] = [caption_field, PE_VIDEO_KEYWORDS]
                    .map(|field| push(&mut texts, fields[field].as_str().unwrap_or_default()));
                Member::Texts { caption, keywords }
            };
            members.push((name, member));
        }
        members.sort_by(|(left, _), (right, _)| texts[left.clone()].cmp(&texts[right.clone()]));
        for group in members.chunk_by(|(left, _), (right, _)| texts[left.clone()] == texts[right.clone()]) {
            let film = group.iter().find_map(|(_, member)| match member {
                Member::Film(bytes) => Some(bytes.clone()),
                Member::Texts { .. } => None,
            });
            let Some(bytes) = film else {
                continue;
            };
            films.member(&archive, bytes, &texts[group[0].0.clone()], "")?;
            for (_, member) in group {
                if let Member::Texts { caption, keywords } = member {
                    films.whole(Role::Caption, &texts[caption.clone()]);
                    let keywords = texts[keywords.clone()].split(',');
                    keywords.for_each(|keyword| films.whole(Role::Grounding, keyword.trim()));
                }
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nan_outside_a_string_reads_as_null() {
        let mut strict = Vec::new();
        without_nan(br#"{"a": NaN, "b": "NaN \" NaN", "c": [-Infinity, 1]}"#, &mut strict);
        assert_eq!(strict, br#"{"a": null, "b": "NaN \" NaN", "c": [null, 1]}"#);
    }
}
