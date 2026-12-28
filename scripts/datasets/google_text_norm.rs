//! Google Text Normalization, of Sproat and Jaitly: English as it is written and as it is read
//! aloud.
//!
//! Its tokens fall into the classes PLAIN, PUNCT, DATE, CARDINAL, ORDINAL, DECIMAL, MONEY, MEASURE,
//! TIME, TELEPHONE, ELECTRONIC, FRACTION, ADDRESS, LETTERS, VERBATIM and DIGIT: the ways to write
//! dates, digits, sums, measures and addresses that a search through mail, messages and notes on a
//! device has to see past.
//!
//! The authors' own bucket, `storage.googleapis.com/text-normalization/en_with_types.tgz`, no
//! longer gives access. The hub's `pavanBuduguppa/asr_inverse_text_normalization` holds the same
//! table as `en_train.csv`, about 325 MB, a row for each token with `sentence_id`, `token_id`,
//! `class`, `before` as written, such as `$3.00`, and `after` as spoken, such as `three dollars`.
//! Its test file has only `before`, so it is not fetched. The set joins the tokens into whole
//! sentences.
//!
//! File: scripts/datasets/google_text_norm.rs
//! Author: Ash Vardanian
//! Date: July 5, 2026

use std::path::Path;

use anyhow::{Result, ensure};
use forkunion as fu;

use crate::library::downloads_and_row_readers::{Dataset, Draw, Reader, Set, Source};
use crate::library::worker_pools_and_footprint::try_fold;

pub const DATASET: Dataset = Dataset {
    name: "google-text-norm",
    sources: &[Source::Hub {
        repository: "pavanBuduguppa/asr_inverse_text_normalization",
        revision: "main",
        patterns: &["en_train.csv"],
    }],
    sets: &[Set {
        name: "google-text-norm",
        folder: "google-text-norm",
        reader: Reader::Pairs { columns: ["written", "spoken"], read },
    }],
};

/// The tokens as a sentence: marks stand beside the word they belong to.
fn join_tokens<'a>(tokens: impl Iterator<Item = (&'a str, &'a str)>) -> String {
    let (mut sentence, mut is_quoting, mut is_glued) = (String::new(), false, true);
    for (written, shown) in tokens {
        let closes =
            matches!(written, "." | "," | ";" | ":" | "!" | "?" | ")" | "]" | "}" | "%" | "…" | "”" | "'s" | "'")
                || written == "\"" && is_quoting;
        if !is_glued && !closes {
            sentence.push(' ');
        }
        sentence.push_str(shown);
        is_glued = matches!(written, "(" | "[" | "{" | "“") || written == "\"" && !is_quoting;
        is_quoting ^= written == "\"";
    }
    sentence
}

fn read(download: &Path, draws: &mut [Draw], pool: &mut fu::ThreadPool) -> Result<()> {
    let path = download.join("en_train.csv");
    let mut sentences: Vec<Vec<(String, String)>> = Vec::new();
    let mut number = String::new();
    for row in csv::Reader::from_path(&path)?.records() {
        let row = row?;
        ensure!(row.len() == 5, "a row of {} fields", row.len());
        if row[0] != number || sentences.is_empty() {
            number = row[0].to_string();
            sentences.push(Vec::new());
        }
        sentences.last_mut().unwrap().push((row[3].to_string(), row[4].to_string()));
    }
    let chunks: Vec<&[Vec<(String, String)>]> = sentences.chunks(8192).collect();
    try_fold(pool, chunks.len(), draws, |draw, at| {
        let sentences = chunks[at];
        let pairs = sentences.iter().map(|tokens| {
            let written = join_tokens(tokens.iter().map(|(written, _)| (written.as_str(), written.as_str())));
            (written, join_tokens(tokens.iter().map(|(written, spoken)| (written.as_str(), spoken.as_str()))))
        });
        draw.offer(pairs);
        Ok(())
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn marks_stand_beside_their_words() {
        let tokens = ["\"", "2010", "FINA", "(", "final", ")", "\"", "of", "July", "."];
        assert_eq!(join_tokens(tokens.iter().map(|token| (*token, *token))), "\"2010 FINA (final)\" of July.");
    }
}
