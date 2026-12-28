//! The test texts by their pieces, and the rule by which a training text holds one of them.
//!
//! File: scripts/tools/overlap_check_index.rs
//! Author: Ash Vardanian
//! Date: December 27, 2026

use std::collections::{HashMap, HashSet};

use rayon::prelude::*;

use crate::overlap_check_text::{Folded, count_letters, numbers};

/// A piece is this many letters.
pub const PIECE: usize = 30;
/// A test text gives a piece at every fifth letter, and its last one.
const STRIDE: usize = 5;
/// Under this many letters a test text is weak evidence inside a text of over twice its letters.
const SHORT_PHRASE: usize = 100;
pub const PHRASE_IN_LONGER_TEXT: &str = "short phrase in a longer text";
/// Kept apart from the phrases, as in a set of single sentences these are copies.
pub const COPY_OF_SHORT_TEXT: &str = "whole copy of a text under 30 letters";
pub const DOCSTRING: &str = "docstring of a test function";
pub const COPY_WITH_OTHER_NUMBERS: &str = "long run with other numbers";
/// Most are one template about another subject.
pub const OTHER_NUMBERS: &str = "other numbers";
/// So many letters and digits in a row, or half of a shorter text's, are copied.
const LONG_RUN: usize = 200;
/// Functions are compared by runs of this many words.
const WORDS: usize = 4;
const WHOLE: &str = "1.00";
const COPY: &str = "0.80";
const FILTER_BITS: u32 = 30;
const BUCKET_BITS: u32 = 24;

#[derive(Clone, Copy, PartialEq)]
pub enum Kind {
    /// Found by its pieces, or whole when under 30 letters.
    Passage,
    /// An abstract, which training sets cut short and spell differently: half of its pieces and a
    /// long run are enough.
    Paper,
    /// As a passage, but many functions share one.
    Docstring,
    /// Found whole, by letters and numbers.
    Question,
}

pub struct TestText {
    /// As the lists name it: `miracl-th passage 17`.
    pub label: String,
    pub text: String,
    pub kind: Kind,
    /// Longer training texts, in bytes, are not compared whole with this one.
    pub longest_whole: usize,
    /// What a docstring describes.
    pub function: Option<String>,
}

struct Entry {
    test: TestText,
    letters: usize,
    numbers: HashMap<String, usize>,
    pieces: usize,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Match {
    pub label: String,
    /// Of the test text's pieces, as the lists print it.
    pub share: String,
    /// Why this is no evidence of a copy, if it is not.
    pub weakness: Option<&'static str>,
}

pub struct Index {
    entries: Vec<Entry>,
    /// Every piece of every test text in order, beside the entry it is from.
    pieces: Vec<(u64, u32)>,
    /// Where the pieces with each `BUCKET_BITS` top bits start.
    buckets: Vec<u32>,
    filter: Vec<u64>,
    whole: HashMap<Vec<u32>, Vec<u32>>,
    questions: HashMap<Vec<u32>, Vec<u32>>,
    /// The runs of four words in the function beside a docstring, by the docstring's label.
    functions: HashMap<String, HashSet<Vec<String>>>,
}

fn word_runs(code: &str) -> HashSet<Vec<String>> {
    let is_mark = |character: char| !character.is_alphanumeric() && character != '_';
    let words: Vec<_> = code.split(is_mark).filter(|word| !word.is_empty()).map(str::to_string).collect();
    words.windows(WORDS.min(words.len()).max(1)).map(<[_]>::to_vec).collect()
}

/// The longest stretch that both hold.
fn longest_run(left: &[u32], right: &[u32]) -> usize {
    let (mut runs, mut longest) = (vec![0; left.len() + 1], 0);
    for letter in right {
        for at in (0..left.len()).rev() {
            runs[at + 1] = if left[at] == *letter { runs[at] + 1 } else { 0 };
            longest = longest.max(runs[at + 1]);
        }
    }
    longest
}

/// Calls `visit` with the hash of the 30 letters at every position.
#[inline]
fn for_each_piece(letters: &[u32], mut visit: impl FnMut(u64)) {
    const BASE: u64 = 0x9E37_79B9_7F4A_7C15;
    const MIX: u64 = 0xD6E8_FEB8_6659_FD93;
    const LEAVING: u64 = BASE.wrapping_pow(PIECE as u32);
    let mixed = |letter: u32| {
        let product = (letter as u64 + 1).wrapping_mul(MIX);
        product ^ (product >> 29)
    };
    let mut rolling = 0u64;
    for (at, &letter) in letters.iter().enumerate() {
        rolling = rolling.wrapping_mul(BASE).wrapping_add(mixed(letter));
        if at >= PIECE {
            rolling = rolling.wrapping_sub(mixed(letters[at - PIECE]).wrapping_mul(LEAVING));
        }
        if at + 1 >= PIECE {
            let product = rolling.wrapping_mul(MIX);
            visit(product ^ (product >> 31));
        }
    }
}

/// The filter's word and bit for a piece.
#[inline]
fn filter_place(piece: u64) -> (usize, u64) {
    let bit = piece >> (64 - FILTER_BITS);
    ((bit >> 6) as usize, 1 << (bit & 63))
}

impl Index {
    pub fn new(tests: Vec<TestText>) -> Self {
        let folded: Vec<Folded> = tests.par_iter().map(|test| Folded::of(&test.text)).collect();
        let (mut whole, mut questions) = (HashMap::<_, Vec<u32>>::new(), HashMap::<_, Vec<u32>>::new());
        let mut pieces = Vec::new();
        let mut entries = Vec::with_capacity(tests.len());
        let functions = tests.iter().filter_map(|test| Some((test.label.clone(), word_runs(test.function.as_ref()?))));
        let functions = functions.collect();
        for (test, Folded { letters, letters_and_numbers }) in tests.into_iter().zip(folded) {
            let owner = entries.len() as u32;
            let before = pieces.len();
            if test.kind == Kind::Question {
                questions.entry(letters_and_numbers).or_default().push(owner);
            } else if letters.len() < PIECE {
                if letters.len() >= 8 {
                    whole.entry(letters).or_default().push(owner);
                }
            } else {
                let (mut at, last) = (0, letters.len() - PIECE);
                for_each_piece(&letters, |piece| {
                    if at % STRIDE == 0 || at == last {
                        pieces.push((piece, owner));
                    }
                    at += 1;
                });
            }
            entries.push(Entry {
                letters: count_letters(&test.text),
                numbers: numbers(&test.text),
                pieces: pieces.len() - before,
                test,
            });
        }
        pieces.par_sort_unstable();
        let mut buckets = vec![0u32; (1 << BUCKET_BITS) + 1];
        let mut filter = vec![0u64; 1 << (FILTER_BITS - 6)];
        for &(piece, _) in &pieces {
            buckets[(piece >> (64 - BUCKET_BITS)) as usize + 1] += 1;
            let (word, bit) = filter_place(piece);
            filter[word] |= bit;
        }
        for bucket in 1..buckets.len() {
            buckets[bucket] += buckets[bucket - 1];
        }
        Self { entries, pieces, buckets, filter, whole, questions, functions }
    }

    pub fn piece_count(&self) -> usize {
        self.pieces.len()
    }

    /// The entries that `text` holds, with their shares.
    fn held(&self, text: &str, is_key: bool, folded: &mut Folded, held: &mut Vec<(u32, String)>) {
        if text.len() < 8 {
            return;
        }
        folded.refill(text);
        let fits = |&&owner: &&u32| text.len() <= self.entries[owner as usize].test.longest_whole;
        if let Some(owners) = self.questions.get(&folded.letters_and_numbers) {
            held.extend(owners.iter().filter(fits).map(|&owner| (owner, WHOLE.to_string())));
        }
        if is_key {
            return;
        }
        if folded.letters.len() < PIECE {
            if let Some(owners) = self.whole.get(&folded.letters) {
                held.extend(owners.iter().filter(fits).map(|&owner| (owner, WHOLE.to_string())));
            }
            return;
        }
        let mut found = Vec::new();
        for_each_piece(&folded.letters, |piece| {
            let (word, bit) = filter_place(piece);
            if self.filter[word] & bit != 0 {
                found.push(piece);
            }
        });
        found.sort_unstable();
        found.dedup();
        let mut owners = Vec::new();
        for piece in found {
            let bucket = (piece >> (64 - BUCKET_BITS)) as usize;
            let candidates = &self.pieces[self.buckets[bucket] as usize..self.buckets[bucket + 1] as usize];
            owners.extend(candidates.iter().filter(|candidate| candidate.0 == piece).map(|candidate| candidate.1));
        }
        owners.sort_unstable();
        for same in owners.chunk_by(|left, right| left == right) {
            let Entry { pieces, test, .. } = &self.entries[same[0] as usize];
            // The lists compare the share as they print it, so 79.5% passes for 80%.
            let share = format!("{:.2}", same.len() as f64 / *pieces as f64);
            if share.as_str() >= if test.kind == Kind::Paper { "0.50" } else { COPY } {
                held.push((same[0], share));
            }
        }
    }

    /// The test texts that one column of one row holds; a list column has several texts, whose
    /// numbers count together.
    pub fn matches(&self, texts: &[&str], is_key: bool, folded: &mut Folded) -> HashSet<Match> {
        let mut held = Vec::new();
        for text in texts {
            self.held(text, is_key, folded, &mut held);
        }
        if held.is_empty() {
            return HashSet::new();
        }
        let present = numbers(&texts.join(" "));
        let longest = texts.iter().map(|text| count_letters(text)).max().unwrap_or(0);
        let has_numbers = |entry: &Entry| {
            let shared: usize =
                entry.numbers.iter().map(|(number, &count)| count.min(*present.get(number).unwrap_or(&0))).sum();
            5 * shared >= 4 * entry.numbers.values().sum::<usize>()
        };
        let has_long_run = |entry: &Entry| {
            let test = Folded::of(&entry.test.text).letters_and_numbers;
            let run = |text: &&str| longest_run(&test, &Folded::of(text).letters_and_numbers);
            texts.iter().map(run).max().unwrap_or(0) >= LONG_RUN.min(test.len().div_ceil(2))
        };
        // The first match wins; questions and papers lead, as other numbers do not clear them.
        let weakness = |entry: &Entry, share: &str| match (entry.test.kind, entry.letters) {
            (Kind::Question, _) => None,
            (Kind::Paper, _) if has_long_run(entry) => None,
            (Kind::Paper, _) if share < COPY => Some(OTHER_NUMBERS),
            (_, letters) if !has_numbers(entry) => {
                let is_copy = letters >= SHORT_PHRASE && has_long_run(entry);
                Some(if is_copy { COPY_WITH_OTHER_NUMBERS } else { OTHER_NUMBERS })
            }
            (_, letters) if letters < PIECE => Some(COPY_OF_SHORT_TEXT),
            (Kind::Docstring, _) => Some(DOCSTRING),
            (_, letters) if letters < SHORT_PHRASE && longest > 2 * letters => Some(PHRASE_IN_LONGER_TEXT),
            _ => None,
        };
        held.into_iter()
            .map(|(owner, share)| {
                let entry = &self.entries[owner as usize];
                Match { label: entry.test.label.clone(), weakness: weakness(entry, &share), share }
            })
            .collect()
    }

    /// Whether the texts hold half of the function that the docstring with this label describes.
    pub fn holds_function(&self, label: &str, texts: &[&str]) -> bool {
        let Some(function) = self.functions.get(label) else { return false };
        let held: HashSet<_> = texts.iter().flat_map(|text| word_runs(text)).collect();
        2 * function.intersection(&held).count() >= function.len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const RIVER: &str = "The River Orwell flows through Suffolk from Ipswich to the sea at Felixstowe, where in 1887 a dock \
                         was opened, and it is crossed by a bridge of 1,287 metres.";

    fn find(test: &str, training: &str) -> Option<Match> {
        find_kind(Kind::Passage, test, training)
    }

    fn find_kind(kind: Kind, test: &str, training: &str) -> Option<Match> {
        let test = TestText { label: "test".into(), text: test.into(), kind, longest_whole: 700, function: None };
        Index::new(vec![test]).matches(&[training], false, &mut Folded::default()).into_iter().next()
    }

    #[test]
    fn a_footnote_mark_and_a_title_do_not_hide_a_copy() {
        let training = format!("Orwell (river)\n{}", RIVER.replace("sea", "sea[3]").replace("1,287", "1287"));
        assert_eq!(find(RIVER, &training), Some(Match { label: "test".into(), share: WHOLE.into(), weakness: None }));
    }

    #[test]
    fn a_short_name_is_weak_and_found_only_whole() {
        assert_eq!(find("Felixstowe Dock", "felixstowe  dock!").unwrap().weakness, Some(COPY_OF_SHORT_TEXT));
        assert_eq!(find("Felixstowe Dock", RIVER), None);
    }

    #[test]
    fn a_phrase_is_weak_only_inside_a_text_over_twice_as_long() {
        let phrase = "flows through Suffolk from Ipswich to the sea";
        assert_eq!(find(phrase, RIVER).unwrap().weakness, Some(PHRASE_IN_LONGER_TEXT));
        assert_eq!(find(phrase, &format!("It {phrase}.")).unwrap().weakness, None);
    }

    #[test]
    fn four_fifths_of_the_pieces_are_a_copy_and_79_percent_are_not() {
        // 100 pieces: letters that never repeat a run of 30, so the first n pieces are 5n + 25
        // letters.
        let mut state = 7u32;
        let letters: String = (0..525)
            .map(|_| {
                state = state.wrapping_mul(1_103_515_245).wrapping_add(12_345);
                (b'a' + (state >> 16) as u8 % 26) as char
            })
            .collect();
        assert_eq!(find(&letters, &letters[..5 * 80 + 25]).unwrap().share, "0.80");
        assert_eq!(find(&letters, &letters[..5 * 79 + 25]), None);
    }

    #[test]
    fn other_numbers_are_a_copy_only_beside_a_long_run() {
        let weakness = |training: &str| find(RIVER, training).unwrap().weakness;
        assert_eq!(weakness(&RIVER.replace("1,287", "1,300")), Some(COPY_WITH_OTHER_NUMBERS));
        assert_eq!(weakness(&RIVER.replace("Suffolk", "Suffolk 7").replace("1887", "1978")), Some(OTHER_NUMBERS));
    }

    #[test]
    fn an_abstract_cut_short_is_a_copy() {
        let short = &RIVER[..100];
        assert_eq!(find(RIVER, short), None);
        assert_eq!(find_kind(Kind::Paper, RIVER, short).unwrap().weakness, None);
    }
}
