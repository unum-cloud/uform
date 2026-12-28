//! The words that link to an article, as queries for its lead.
//!
//! File: scripts/datasets/wikipedia_pairs_link.rs
//! Author: Ash Vardanian
//! Date: December 27, 2026

use std::fs::File;
use std::path::Path;

use memmap2::Mmap;
use rayon::prelude::*;
use stringzilla::hash;

use crate::Failure;
use crate::wikipedia_pairs_articles::{is_list_item, is_table_row};
use crate::wikipedia_pairs_leads::Leads;
use crate::wikipedia_pairs_source::{Document, page_of};

/// The least share of the links with the same words that reach the article they are a query for.
const LEAST_SHARE: f64 = 0.5;
const WORDS_PER_ARTICLE: usize = 3;
const OTHER_LEADS: usize = 2;
const MOST_WORD_BYTES: usize = 200;

/// Appends the links of a document's prose to a spill, each as the page it reaches, a length and
/// the words.
pub fn spill(document: &Document, proses: &[Option<String>], spill: &mut Vec<u8>) {
    let own = page_of(document.key);
    for link in &document.links {
        let (target, Some(words)) = (page_of(link.target), document.text.get(link.start..link.end)) else { continue };
        let words = words.trim();
        let is_told = proses.get(link.section).is_some_and(Option::is_some);
        if !is_told || target.wiki != own.wiki || target == own || words.len() > MOST_WORD_BYTES {
            continue;
        }
        let line = document.text[..link.start].rfind('\n').map_or(0, |end| end + 1);
        let line = &document.text[line..link.end];
        if is_table_row(line) || is_list_item(line) || words.contains('\n') || !words.contains(char::is_alphabetic) {
            continue;
        }
        spill.extend(target.page.to_le_bytes());
        spill.push(words.len() as u8);
        spill.extend(words.as_bytes());
    }
}

/// How the words of a link relate to the title of the article it reaches.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Likeness {
    /// The title, but for case, punctuation and a qualifier in brackets.
    Same,
    /// A part of the title, or more than it.
    Part,
    Other,
}

fn letters(text: &str) -> String {
    text.chars().flat_map(char::to_lowercase).filter(|letter| letter.is_alphanumeric()).collect()
}

pub fn likeness(words: &str, title: &str) -> Likeness {
    let (words, whole, bare) = (letters(words), letters(title), letters(title.split(" (").next().unwrap_or(title)));
    if words == whole || words == bare {
        Likeness::Same
    } else if whole.contains(&words) || words.contains(&bare) && !bare.is_empty() {
        Likeness::Part
    } else {
        Likeness::Other
    }
}

/// Words as a query, the article most of their links reach, and other articles they reach
/// elsewhere.
pub struct Query {
    pub words: Box<str>,
    pub target: u32,
    pub others: Vec<u32>,
    pub links: u32,
    pub likeness: Likeness,
}

/// Links and queries by likeness to the title, before the selection.
#[derive(Default, Clone, Copy)]
pub struct Likenesses {
    pub links: [u64; 3],
    pub queries: [u64; 3],
}

/// The queries of one edition from its spilled links, in the order of a hash.
///
/// Words that repeat a title say no more than the row of the lead itself, so they stay only where
/// they also reach other articles, and fill at most `title_share` of the rows.
pub fn queries(
    path: &Path,
    leads: &Leads,
    least_links: u32,
    title_share: f64,
) -> Result<(Vec<Query>, Likenesses), Failure> {
    let file = File::open(path)?;
    if file.metadata()?.len() == 0 {
        return Ok(Default::default());
    }
    // SAFETY: nothing else writes to this program's scratch file.
    let spilled = unsafe { Mmap::map(&file)? };
    let (mut links, mut at) = (Vec::new(), 0);
    let words_at = |at: usize| &spilled[at + 5..at + 5 + spilled[at + 4] as usize];
    while at < spilled.len() {
        let words = words_at(at);
        links.push((hash(words), u32::from_le_bytes(spilled[at..at + 4].try_into()?), at));
        at += 5 + words.len();
    }
    links.par_sort_unstable();
    let query = |links: &[(u64, u32, usize)]| {
        let mut reached: Vec<_> =
            links.chunk_by(|a, b| a.1 == b.1).map(|same| (same.len() as u32, same[0].1)).collect();
        reached.sort_by_key(|&(count, page)| (std::cmp::Reverse(count), page));
        let target = leads.find(reached[0].1)?;
        if reached[0].0 < least_links || f64::from(reached[0].0) < LEAST_SHARE * links.len() as f64 {
            return None;
        }
        let words = std::str::from_utf8(words_at(links[0].2)).expect("words this program wrote");
        let is_ambiguous = reached.get(1).is_some_and(|second| second.0 == reached[0].0);
        let is_held_out = leads.by_page[target as usize].is_held_out;
        let trains = |at: &u32| is_held_out || !leads.by_page[*at as usize].is_held_out;
        let others = reached[1..].iter().filter_map(|&(_, page)| leads.find(page)).filter(trains).take(OTHER_LEADS);
        (!is_ambiguous).then(|| Query {
            words: words.into(),
            target,
            others: others.collect(),
            links: reached[0].0,
            likeness: likeness(words, leads.texts(target).0),
        })
    };
    let mut queries: Vec<_> = links.par_chunk_by(|a, b| a.0 == b.0).filter_map(query).collect();
    drop(links);
    let mut likenesses = Likenesses::default();
    for query in &queries {
        likenesses.links[query.likeness as usize] += u64::from(query.links);
        likenesses.queries[query.likeness as usize] += 1;
    }
    queries.retain(|query| query.likeness != Likeness::Same || !query.others.is_empty());
    queries.par_sort_by_key(|query| (query.target, query.likeness == Likeness::Same, std::cmp::Reverse(query.links)));
    let mut queries: Vec<_> = {
        let (mut last, mut taken) = (u32::MAX, 0);
        let is_kept = |query: &Query| {
            taken = if query.target == last { taken + 1 } else { 1 };
            last = query.target;
            taken <= WORDS_PER_ARTICLE
        };
        queries.into_iter().filter(is_kept).collect()
    };
    queries.par_sort_by_cached_key(|query| hash(query.words.as_bytes()));
    let told = queries.iter().filter(|query| query.likeness != Likeness::Same).count();
    let (mut titles, most) = (0, (told as f64 * title_share / (1.0 - title_share)) as usize);
    queries.retain(|query| {
        titles += usize::from(query.likeness == Likeness::Same);
        query.likeness != Likeness::Same || titles <= most
    });
    Ok((queries, likenesses))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::wikipedia_pairs_leads::LeadWriter;

    #[test]
    fn queries_follow_most_links_and_repel_the_other_articles() {
        let folder = std::env::temp_dir().join(format!("wikipedia-pairs-{}", std::process::id()));
        std::fs::create_dir_all(&folder).unwrap();
        let mut writer = LeadWriter::new(&folder.join("leads")).unwrap();
        let titles = ["Mercury (planet)", "Mercury (element)", "Venus"];
        for (page, title) in titles.iter().enumerate() {
            writer.push((page as u128 + 1) << 80, 0, false, title, "text").unwrap();
        }
        let leads = writer.finish().unwrap();
        let mut spilled = Vec::new();
        let links = [
            (1, "Mercury"),
            (1, "Mercury"),
            (1, "Mercury"),
            (2, "Mercury"),
            (3, "Venus"),
            (3, "Venus"),
            (3, "morning star"),
        ];
        for (page, words) in links {
            spilled.extend(u32::to_le_bytes(page));
            spilled.push(words.len() as u8);
            spilled.extend(words.as_bytes());
        }
        std::fs::write(folder.join("links"), spilled).unwrap();
        let (mut queries, _) = queries(&folder.join("links"), &leads, 1, 0.5).unwrap();
        std::fs::remove_dir_all(&folder).unwrap();
        queries.sort_by(|a, b| a.words.cmp(&b.words));
        let found: Vec<_> = queries.iter().map(|query| (&*query.words, query.target, query.others.clone())).collect();
        assert_eq!(found, [("Mercury", 0, vec![1]), ("morning star", 2, vec![])]);
    }
}
