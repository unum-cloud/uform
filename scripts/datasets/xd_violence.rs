//! XD-Violence: 4,750 videos from films and the web, 217 hours, about 120 GB.
//!
//! It is the largest corpus of violence with weak labels: scenes of films, sports, news and footage
//! from the web, each tagged with up to three of six classes of violence or as non-violent. The
//! hub's `jherng/xd-violence` ships every video as MP4 under `data/video/<range>/` with its labels
//! in its name, as `<title>__#<from>_<to>_label_B2-G-0.mp4`: `A` non-violent, `B1` fighting, `B2`
//! shooting, `B4` riot, `B5` abuse, `B6` car accident, `G` explosion, and `0` to pad.
//!
//! Each video is cut at its keyframes into clips of about 10 s, captioned with the names of its
//! classes and grounded by the same classes in the words of EmbedEval's prompts. The labels are of
//! whole videos, so the calm clips of a violent video carry its violent labels too. The few videos
//! of 10 bits are transcoded to H.264 of 8 bits first. The arrays of C3D and I3D features are not
//! fetched.
//!
//! The training ranges are packed as `xd-violence`, and `test_videos/` is held out for evaluation
//! and packed apart, as `xd-violence-heldout`. That folder's place in `data/video/` is the one that
//! the Python downloader before this file read, and was not checked against a download.
//!
//! File: scripts/datasets/xd_violence.rs
//! Author: Ash Vardanian
//! Date: December 13, 2026

use std::path::Path;

use anyhow::Result;

use crate::library::downloads_and_row_readers::{
    Dataset, FilmReader, Films, Reader, Role, Set, Source, file_stem, glob_paths, parent_name,
};

pub const DATASET: Dataset = Dataset {
    name: "xd-violence",
    sources: &[Source::Hub {
        repository: "jherng/xd-violence",
        revision: "main",
        patterns: &["data/video/*", "data/*.txt"],
    }],
    sets: &[
        Set {
            name: "xd-violence",
            folder: "xd-violence",
            reader: Reader::Films(FilmReader {
                corpus: "XD-Violence",
                subsets: ["captioned", "uncaptioned"],
                list: list_training,
            }),
        },
        Set {
            name: "xd-violence-heldout",
            folder: "xd-violence-heldout",
            reader: Reader::Films(FilmReader {
                corpus: "XD-Violence",
                subsets: ["captioned", "uncaptioned"],
                list: list_held_out,
            }),
        },
    ],
};

/// XD-Violence's classes: a file name's code, its caption, and its words in EmbedEval's prompts.
const CLASSES: [(&str, &str, &str); 7] = [
    ("A", "non-violent scene", "normal activity"),
    ("B1", "fighting", "fighting"),
    ("B2", "shooting", "shooting"),
    ("B4", "riot", "a riot"),
    ("B5", "abuse", "abuse"),
    ("B6", "car accident", "a car accident"),
    ("G", "explosion", "an explosion"),
];

fn list_training(download: &Path, films: &mut Films) -> Result<()> {
    list_videos(download, films, false)
}

fn list_held_out(download: &Path, films: &mut Films) -> Result<()> {
    list_videos(download, films, true)
}

fn list_videos(folder: &Path, films: &mut Films, is_held_out: bool) -> Result<()> {
    let mut category = String::new();
    for path in glob_paths(folder, "data/video/**/*.mp4")? {
        if (parent_name(&path)? == "test_videos") != is_held_out {
            continue;
        }
        let stem = file_stem(&path)?;
        let codes = stem.rsplit_once("_label_").map_or(stem, |(_, codes)| codes);
        let classes = || codes.split('-').filter_map(|code| CLASSES.iter().find(|(known, ..)| *known == code));
        category.clear();
        for (at, (code, ..)) in classes().enumerate() {
            category.push_str(if at == 0 { "" } else { "-" });
            category.push_str(code);
        }
        films.file(&path, stem, &category)?;
        classes().for_each(|(_, caption, _)| films.whole(Role::Caption, caption));
        classes().for_each(|(.., grounding)| films.whole(Role::Grounding, grounding));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_test_videos_are_in_the_held_out_set_alone() {
        let download = tempfile::tempdir().unwrap();
        for name in ["1-1004/a__#0_9_label_A.mp4", "1-1004/b__#0_9_label_G-0-0.mp4", "test_videos/c_label_B1-0-0.mp4"] {
            let path = download.path().join("data/video").join(name);
            std::fs::create_dir_all(path.parent().unwrap()).unwrap();
            std::fs::write(path, "film").unwrap();
        }
        let (mut training, mut held_out) = (Films::default(), Films::default());
        list_training(download.path(), &mut training).unwrap();
        list_held_out(download.path(), &mut held_out).unwrap();
        assert_eq!((training.count(), held_out.count()), (2, 1));
    }
}
