//! HMDB-51: 6,766 clips of 51 actions, about 2 GB.
//!
//! The hub's `CVML-TueAI/HMDB51` ships the original files, `hmdb51_org/<action>/<name>.avi`, beside
//! copies of them in `web-dataset/*.tar` and `data/*.parquet`, which are not fetched.
//! `download_hmdb51.py` takes another copy, `jxie/hmdb51`, as a small test alone.
//!
//! Each film is cut at its keyframes into clips. HMDB-51 has no descriptions, so every clip is
//! uncaptioned and grounded by its action and by the tags that its file's name ends with: the
//! visible part of the body, the motion of the camera, the number of people, the viewpoint and the
//! quality.
//!
//! File: scripts/datasets/hmdb51.rs
//! Author: Ash Vardanian
//! Date: December 15, 2026

use std::path::Path;

use anyhow::Result;

use crate::library::downloads_and_row_readers::{
    Dataset, FilmReader, Films, Reader, Role, Set, Source, file_stem, glob_paths, parent_name,
};

pub const DATASET: Dataset = Dataset {
    name: "hmdb51",
    sources: &[Source::Hub { repository: "CVML-TueAI/HMDB51", revision: "main", patterns: &["hmdb51_org/*"] }],
    sets: &[Set {
        name: "hmdb51",
        folder: "hmdb51",
        reader: Reader::Films(FilmReader { corpus: "HMDB-51", subsets: ["captioned", "uncaptioned"], list }),
    }],
};

/// What HMDB-51's file-name tags mean; a count of people it does not name is three or more.
const HMDB51_TAGS: [(&str, &str); 15] = [
    ("f", "full body visible"),
    ("u", "upper body visible"),
    ("l", "lower body visible"),
    ("h", "only the head visible"),
    ("cm", "moving camera"),
    ("nm", "static camera"),
    ("np1", "one person"),
    ("np2", "two people"),
    ("fr", "front view"),
    ("ba", "back view"),
    ("le", "left side view"),
    ("ri", "right side view"),
    ("bad", "low video quality"),
    ("med", "medium video quality"),
    ("goo", "good video quality"),
];

/// The tags an HMDB-51 name ends with, `_<body>_<motion>_<people>_<view>_<quality>_<number>`.
fn hmdb51_tags(stem: &str) -> Option<[&str; 5]> {
    let mut parts = stem.rsplit('_');
    let [number, quality, view, people, motion, body] = [(); 6].map(|()| parts.next());
    parts.next()?;
    let digits = |text: &str| !text.is_empty() && text.bytes().all(|byte| byte.is_ascii_digit());
    let tags = [body?, motion?, people?, view?, quality?];
    let known = digits(number?)
        && matches!(tags[0], "f" | "u" | "l" | "h")
        && matches!(tags[1], "cm" | "nm")
        && tags[2].strip_prefix("np").is_some_and(digits)
        && matches!(tags[3], "fr" | "ba" | "le" | "ri")
        && matches!(tags[4], "bad" | "med" | "goo");
    known.then_some(tags)
}

fn list(folder: &Path, films: &mut Films) -> Result<()> {
    let mut action = String::new();
    for path in glob_paths(folder, "hmdb51_org/*/*.avi")? {
        let (stem, folder) = (file_stem(&path)?, parent_name(&path)?);
        films.file(&path, stem, folder)?;
        action.clear();
        action.extend(folder.chars().map(|character| if character == '_' { ' ' } else { character }));
        films.whole(Role::Grounding, &action);
        for tag in hmdb51_tags(stem).into_iter().flatten() {
            let meaning = HMDB51_TAGS.iter().find(|(known, _)| *known == tag);
            films.whole(Role::Grounding, meaning.map_or("three or more people", |(_, meaning)| meaning));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_name_ends_with_its_tags() {
        let tags = hmdb51_tags("Veoh_Alpha_Dog_1_brush_hair_h_nm_np1_le_goo_2");
        assert_eq!(tags, Some(["h", "nm", "np1", "le", "goo"]));
        assert_eq!(hmdb51_tags("brush_hair_h_nm_np1_le_goo"), None);
    }
}
