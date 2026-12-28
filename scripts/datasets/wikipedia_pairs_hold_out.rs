//! One list of the articles that never train.
//!
//! File: scripts/datasets/wikipedia_pairs_hold_out.rs
//! Author: Ash Vardanian
//! Date: December 27, 2026

use std::collections::{HashMap, HashSet};
use std::fmt::Write;
use std::path::{Path, PathBuf};

use crate::Failure;
use crate::wikipedia_pairs_source::{Page, Source, keys_and_wikis, page_of};

/// The reason that marks the last documents of the shuffle, which no graph of USearchWiki indexes
/// either.
const HELD_OUT: &str = "usearchwiki-held-out";

#[derive(clap::Args)]
pub struct Arguments {
    /// The main files of USearchWiki: a folder or an `s3://` prefix.
    #[arg(long)]
    source: String,
    #[arg(long)]
    profile: Option<String>,
    /// Articles that hold test passages, as `language`, `article` and `test`, the article a page ID
    /// or a title.
    #[arg(long)]
    tested: PathBuf,
    /// How many documents at the end of the shuffle to hold out.
    #[arg(long, default_value_t = 10_000)]
    count: u64,
    #[arg(long)]
    out: PathBuf,
}

pub fn run(arguments: Arguments) -> Result<(), Failure> {
    let source = Source::open(&arguments.source, arguments.profile.as_deref())?;
    let first = source.rows() - arguments.count;
    let mut lines = std::fs::read_to_string(&arguments.tested)?;
    for (stem, group, first_row) in source.groups() {
        let next = first_row + source.group_rows(stem, group);
        if next <= first {
            continue;
        }
        let (keys, wikis) = keys_and_wikis(&source.read(stem, group, &["key", "collection"])?);
        let names: HashMap<_, _> = wikis.into_iter().collect();
        for key in &keys[first.saturating_sub(first_row) as usize..] {
            let Page { wiki, page } = page_of(*key);
            writeln!(lines, "{}\t{page}\t{HELD_OUT}", names[&wiki])?;
        }
    }
    std::fs::write(arguments.out, lines)?;
    Ok(())
}

/// The articles of one edition that stay out of training.
#[derive(Default)]
pub struct Exclusion {
    held_out: HashSet<u32>,
    pages: HashSet<u32>,
    titles: HashSet<String>,
}

impl Exclusion {
    pub fn load(path: &Path) -> Result<HashMap<String, Self>, Failure> {
        let mut editions: HashMap<String, Self> = HashMap::new();
        for line in std::fs::read_to_string(path)?.lines().skip(1) {
            let mut fields = line.split('\t');
            let (Some(edition), Some(article), Some(reason)) = (fields.next(), fields.next(), fields.next()) else {
                return Err(format!("{line:?} has no three fields").into());
            };
            let edition = editions.entry(edition.into()).or_default();
            if reason == HELD_OUT {
                edition.held_out.insert(article.parse()?);
                continue;
            }
            // A number may be a page or the title of an article about a year.
            article.parse().ok().map(|page| edition.pages.insert(page));
            edition.titles.insert(article.into());
        }
        Ok(editions)
    }

    pub fn is_held_out(&self, page: u32) -> bool {
        self.held_out.contains(&page)
    }

    pub fn is_tested(&self, page: u32, title: &str) -> bool {
        self.pages.contains(&page) || self.titles.contains(title)
    }
}
