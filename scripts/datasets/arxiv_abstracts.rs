//! arXiv abstracts: the title and the abstract of every paper on arXiv up to the end of 2021.
//!
//! The hub's `gfissore/arxiv-abstracts-2021` is one `arxiv-abstracts.jsonl.gz` of arXiv's metadata,
//! whose lines hold `id`, `title` and `abstract` among other fields. The set pairs each title with
//! its abstract, beside the paper's `id`. arXiv wraps lines at about 80 characters and starts each
//! paragraph with two spaces: the wrapped lines of an abstract are joined with a space, and its
//! paragraphs with a line break. A title is one line.
//!
//! An abstract that only says the paper was withdrawn, or points elsewhere, is left out.
//!
//! File: scripts/datasets/arxiv_abstracts.rs
//! Author: Ash Vardanian
//! Date: January 1, 2027

use std::collections::HashMap;
use std::fs::File;
use std::io::BufReader;

use anyhow::Result;
use forkunion as fu;

use crate::library::downloads_and_row_readers::{
    Dataset, Draw, Folders, JsonFields, Reader, Set, Source, for_each_block, rank, write_drawn_shards,
};
use crate::library::parquet_and_tar_shards::train_folder;

pub const DATASET: Dataset = Dataset {
    name: "arxiv-abstracts",
    sources: &[Source::Hub {
        repository: "gfissore/arxiv-abstracts-2021",
        revision: "e4c5fbd4dec8e46a5dc869216fe1c94cc585757a",
        patterns: &["*.jsonl.gz"],
    }],
    sets: &[Set { name: "arxiv-abstracts", folder: "arxiv-abstracts", reader: Reader::Shards(write) }],
};

/// Writes the abstract into `joined` with its wrapped lines joined.
fn unwrap_lines(text: &str, joined: &mut String) {
    joined.clear();
    for line in text.trim().lines() {
        let trimmed = line.trim_start();
        if !joined.is_empty() {
            joined.push(if trimmed.len() < line.len() { '\n' } else { ' ' });
        }
        joined.push_str(trimmed.trim_end());
    }
}

/// Whether the abstract is only a notice that the paper was withdrawn, or points elsewhere.
fn is_notice(text: &str, lowercase: &mut String) -> bool {
    if text.len() >= 300 {
        return false;
    }
    lowercase.clear();
    lowercase.extend(text.chars().map(|letter| letter.to_ascii_lowercase()));
    let phrases = ["no abstract", "without abstract", "been removed", "been replaced", "been merged", "superseded by"];
    let points = ["see ", "please see "].iter().any(|start| lowercase.starts_with(start))
        || phrases.iter().any(|phrase| lowercase.contains(phrase));
    lowercase.contains("withdrawn") || (text.len() < 100 && points)
}

fn write(folders: &Folders, pool: &mut fu::ThreadPool) -> Result<(usize, usize)> {
    let file = File::open(folders.download.join("arxiv-abstracts.jsonl.gz"))?;
    let lines = BufReader::with_capacity(1 << 20, flate2::read::MultiGzDecoder::new(file));
    let mut papers = JsonFields::new(["id", "title", "abstract"]);
    let (mut title, mut text, mut lowercase) = (String::new(), String::new(), String::new());
    let (mut draw, mut ids, mut notices) = (Draw::new(usize::MAX, 0, 1), HashMap::new(), 0);
    for_each_block(lines, |block| {
        papers.read(block)?;
        for [id, wrapped_title, wrapped_abstract] in papers.rows() {
            title.clear();
            for word in wrapped_title.split_whitespace() {
                title.extend([if title.is_empty() { "" } else { " " }, word]);
            }
            unwrap_lines(wrapped_abstract, &mut text);
            if is_notice(&text, &mut lowercase) {
                notices += 1;
                continue;
            }
            draw.offer([(&title, &text)].into_iter());
            ids.entry(rank(&[&title, &text])).or_insert_with(|| id.to_string());
        }
        Ok(())
    })?;
    let (offered, refused) = (draw.offered, draw.refused);
    let kept = Draw::finish(vec![draw]);
    println!(
        "arxiv-abstracts: {notices} abstracts are notices, {refused} pairs are too short or hold one text twice, \
         {} repeat another",
        offered - refused - kept.pairs.len(),
    );
    let folder = train_folder(folders.output, "arxiv-abstracts", "v4")?;
    write_drawn_shards(&folder, "en", &["title", "abstract"], &kept, Some(("id", &ids)), 0, pool)?;
    Ok((offered + notices, kept.pairs.len()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wrapped_lines_join_and_paragraphs_stay() {
        let mut joined = String::new();
        unwrap_lines("  A first line\nwrapped here.\n  A second paragraph.\n", &mut joined);
        assert_eq!(joined, "A first line wrapped here.\nA second paragraph.");
    }

    #[test]
    fn a_notice_is_told_from_an_abstract_that_uses_its_words() {
        let mut lowercase = String::new();
        let mut is = |text| is_notice(text, &mut lowercase);
        assert!(is("This paper has been withdrawn by the author."));
        assert!(is("See hep-ph/0304045"));
        assert!(is("Without abstract."));
        assert!(is("This paper has been superseded by hep-th/0510131."));
        assert!(!is("We show that finitely many edges can be removed."));
        assert!(!is("See-saw mechanisms are reviewed."));
    }
}
