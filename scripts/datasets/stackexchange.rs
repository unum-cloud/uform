//! Stack Exchange: the title and the body of every question, site by site.
//!
//! The hub's `flax-sentence-embeddings/stackexchange_title_body_jsonl` ships a `<site>.jsonl.gz`
//! for each site, whose lines are `{"texts": [title, body], "tags": [...]}`. The set pairs the
//! titles with the bodies, which masked text training reads too.
//!
//! File: scripts/datasets/stackexchange.rs
//! Author: Ash Vardanian
//! Date: July 5, 2026

use std::fmt;
use std::fs::File;
use std::io::BufReader;
use std::path::Path;

use anyhow::{Context, Result};
use forkunion as fu;
use serde::de::{DeserializeSeed, Deserializer, Error as _, IgnoredAny, MapAccess, SeqAccess, Visitor};

use crate::library::downloads_and_row_readers::{Dataset, Draw, Reader, Set, Source, for_each_block, glob_paths};
use crate::library::text_columns_and_folding::html_to_text;
use crate::library::worker_pools_and_footprint::try_fold;

pub const DATASET: Dataset = Dataset {
    name: "stackexchange",
    sources: &[Source::Hub {
        repository: "flax-sentence-embeddings/stackexchange_title_body_jsonl",
        revision: "main",
        patterns: &["*.jsonl.gz"],
    }],
    sets: &[Set {
        name: "stackexchange",
        folder: "stackexchange",
        reader: Reader::Pairs { columns: ["title", "body"], read },
    }],
};

/// Pairs of texts one after another in one buffer, which every block uses again.
#[derive(Default)]
struct ShownPairs {
    texts: String,
    /// Where each pair's second text starts and ends; its first starts where the pair before ends.
    ends: Vec<(usize, usize)>,
}

impl ShownPairs {
    fn clear(&mut self) {
        self.texts.clear();
        self.ends.clear();
    }

    /// Ends the pair whose second text starts at `middle`.
    fn end_pair(&mut self, middle: usize) {
        self.ends.push((middle, self.texts.len()));
    }

    fn pairs(&self) -> impl Iterator<Item = (&str, &str)> {
        let starts = std::iter::once(0).chain(self.ends.iter().map(|&(_, end)| end));
        starts.zip(&self.ends).map(|(start, &(middle, end))| (&self.texts[start..middle], &self.texts[middle..end]))
    }
}

/// A text of a line, shown at the end of the buffer.
struct Shown<'a>(&'a mut String);

impl<'de> DeserializeSeed<'de> for Shown<'_> {
    type Value = ();

    fn deserialize<D: Deserializer<'de>>(self, deserializer: D) -> Result<(), D::Error> {
        deserializer.deserialize_str(self)
    }
}

impl<'de> Visitor<'de> for Shown<'_> {
    type Value = ();

    fn expecting(&self, formatter: &mut fmt::Formatter) -> fmt::Result {
        formatter.write_str("a text")
    }

    fn visit_str<E: serde::de::Error>(self, text: &str) -> Result<(), E> {
        self.0.push_str(&html_to_text(text, true));
        Ok(())
    }
}

/// A line of a Stack Exchange site, as `{"texts": [title, body]}`, under `text`, or the list alone.
struct Line<'a>(&'a mut ShownPairs);

impl<'de> DeserializeSeed<'de> for Line<'_> {
    type Value = ();

    fn deserialize<D: Deserializer<'de>>(self, deserializer: D) -> Result<(), D::Error> {
        deserializer.deserialize_any(self)
    }
}

impl<'de> Visitor<'de> for Line<'_> {
    type Value = ();

    fn expecting(&self, formatter: &mut fmt::Formatter) -> fmt::Result {
        formatter.write_str("a title and a body")
    }

    fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<(), A::Error> {
        let mut line = Some(self);
        while let Some(key) = map.next_key::<&str>()? {
            match (key, line.take()) {
                ("texts" | "text", Some(unread)) => map.next_value_seed(unread)?,
                (_, unread) => {
                    line = unread;
                    map.next_value::<IgnoredAny>()?;
                }
            }
        }
        line.map_or(Ok(()), |_| Err(A::Error::custom("no title and body")))
    }

    fn visit_seq<A: SeqAccess<'de>>(self, mut texts: A) -> Result<(), A::Error> {
        texts.next_element_seed(Shown(&mut self.0.texts))?.ok_or_else(|| A::Error::custom("no title"))?;
        let middle = self.0.texts.len();
        texts.next_element_seed(Shown(&mut self.0.texts))?.ok_or_else(|| A::Error::custom("no body"))?;
        while texts.next_element::<IgnoredAny>()?.is_some() {}
        self.0.end_pair(middle);
        Ok(())
    }
}

/// Reads each line of the block as one value, with one parser whose buffer for escaped text serves
/// them all.
fn show_lines(block: &str, shown: &mut ShownPairs) -> Result<()> {
    shown.clear();
    let mut lines = serde_json::Deserializer::from_str(block);
    for _ in block.lines() {
        Line(shown).deserialize(&mut lines)?;
    }
    Ok(lines.end()?)
}

/// The questions of every site but Stack Overflow, which `stackoverflow` holds with their answers
/// and their code as it was written.
fn read(download: &Path, draws: &mut [Draw], pool: &mut fu::ThreadPool) -> Result<()> {
    let mut paths = glob_paths(download, "*.jsonl.gz")?;
    paths.retain(|path| !path.ends_with("stackoverflow.com-Posts.jsonl.gz"));
    try_fold(pool, paths.len(), draws, |draw, at| {
        let path = &paths[at];
        let lines = BufReader::with_capacity(1 << 20, flate2::read::MultiGzDecoder::new(File::open(path)?));
        let mut shown = ShownPairs::default();
        let offered = for_each_block(lines, |block| {
            show_lines(block, &mut shown)?;
            draw.offer(shown.pairs());
            Ok(())
        });
        offered.with_context(|| path.display().to_string())
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_shape_of_a_line_reads_as_its_title_and_body() {
        let block = concat!(
            "{\"texts\": [\"Caf\\u00e9 &amp; tea\", \"Is \\\"x <b> y\\\"\\nfine?\"], \"tags\": [\"a\"]}\n",
            "{\"id\": 7, \"text\": [\"Plain title\", \"Plain body\", \"extra\"]}\n",
            "[\"Listed title\", \"Listed body\"]\n",
        );
        let mut shown = ShownPairs::default();
        show_lines(block, &mut shown).unwrap();
        let expected =
            [("Café & tea", "Is \"x <b> y\"\nfine?"), ("Plain title", "Plain body"), ("Listed title", "Listed body")];
        assert_eq!(shown.pairs().collect::<Vec<_>>(), expected);
        assert!(show_lines("{\"texts\": [\"only a title\"]}\n", &mut shown).is_err());
        assert!(show_lines("{\"title\": \"x\", \"body\": \"y\"}\n", &mut shown).is_err());
        assert!(show_lines("[\"a title\", \"a body\"]\n\n", &mut shown).is_err());
    }
}
