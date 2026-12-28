//! What of a text is compared: its letters without case, spacing, marks and punctuation, and apart
//! from them its numbers.
//!
//! File: scripts/library/text_columns_and_folding.rs
//! Author: Ash Vardanian
//! Date: December 27, 2026

use std::collections::HashMap;
use std::sync::LazyLock;

use unicode_normalization::char::canonical_combining_class;
use unicode_normalization::{IsNormalized, UnicodeNormalization, is_nfkc_quick};
use unicode_properties::{GeneralCategory, GeneralCategoryGroup, UnicodeGeneralCategory};

const LETTER: u32 = 1 << 21;
const NUMBER: u32 = 1 << 22;
/// NFKC may change the character or join it to the one before.
const UNSTABLE: u32 = 1 << 23;
const CODE_POINT: u32 = LETTER - 1;
/// Capitals write it as two.
const SHARP_S: u32 = 'ß' as u32 | LETTER;
const SMALL_S: u32 = 's' as u32 | LETTER;

/// The lower case of every code point and its flags; small letters that share a capital are one.
static FOLDED: LazyLock<Vec<u32>> = LazyLock::new(|| {
    let fold = |code_point| {
        let Some(character) = char::from_u32(code_point) else { return 0 };
        let lower = match character.to_lowercase().next().unwrap() {
            'ı' => 'i',
            'ς' => 'σ',
            // Greek capitals drop the tonos, and move or keep the dialytika.
            'ά' => 'α',
            'έ' => 'ε',
            'ή' => 'η',
            'ί' | 'ϊ' | 'ΐ' => 'ι',
            'ό' => 'ο',
            'ύ' | 'ϋ' | 'ΰ' => 'υ',
            'ώ' => 'ω',
            lower => lower,
        };
        let kind = match lower.general_category_group() {
            GeneralCategoryGroup::Letter => LETTER,
            GeneralCategoryGroup::Number => NUMBER,
            _ => 0,
        };
        let is_stable =
            canonical_combining_class(character) == 0 && is_nfkc_quick([character].into_iter()) == IsNormalized::Yes;
        lower as u32 | kind | if is_stable { 0 } else { UNSTABLE }
    };
    (0..=char::MAX as u32).map(fold).collect()
});

/// The text's letters after NFKC and lower case, and its letters and numbers together.
#[derive(Default)]
pub struct Folded {
    pub letters: Vec<u32>,
    pub letters_and_numbers: Vec<u32>,
}

impl Folded {
    pub fn of(text: &str) -> Self {
        let mut folded = Self::default();
        folded.refill(text);
        folded
    }

    pub fn refill(&mut self, text: &str) {
        self.letters.clear();
        self.letters_and_numbers.clear();
        let table = FOLDED.as_slice();
        // The last stable character waits, as a mark after it may join it.
        let (mut waiting, mut stretch_start, mut in_stretch) = (0, 0, false);
        for (at, character) in text.char_indices() {
            let entry = table[character as usize];
            if entry & UNSTABLE != 0 {
                in_stretch = true;
                continue;
            }
            if in_stretch {
                text[stretch_start..at].nfkc().for_each(|joined| self.push(table[joined as usize]));
                in_stretch = false;
            } else {
                self.push(waiting);
            }
            (waiting, stretch_start) = (entry, at);
        }
        if in_stretch {
            text[stretch_start..].nfkc().for_each(|joined| self.push(table[joined as usize]));
        } else {
            self.push(waiting);
        }
    }

    #[inline]
    fn push(&mut self, entry: u32) {
        if entry == SHARP_S {
            self.push(SMALL_S);
            return self.push(SMALL_S);
        }
        if entry & LETTER != 0 {
            self.letters.push(entry & CODE_POINT);
        }
        if entry & (LETTER | NUMBER) != 0 {
            self.letters_and_numbers.push(entry & CODE_POINT);
        }
    }
}

/// The letters of the text as it is stored.
pub fn count_letters(text: &str) -> usize {
    text.chars().filter(|&character| FOLDED[character as usize] & LETTER != 0).count()
}

fn is_digit(character: char) -> bool {
    character.is_ascii_digit()
        || !character.is_ascii() && character.general_category() == GeneralCategory::DecimalNumber
}

/// How often each number occurs: footnote marks as `[12]` are left out, and `1,000`, `1.000` and
/// `1 000` are `1000`.
pub fn numbers(text: &str) -> HashMap<String, usize> {
    let characters: Vec<char> = text.nfkc().collect();
    let mut kept = Vec::with_capacity(characters.len());
    let mut at = 0;
    while at < characters.len() {
        if characters[at] == '[' {
            let digits = characters[at + 1..].iter().take_while(|&&character| is_digit(character)).count();
            if digits > 0 && characters.get(at + 1 + digits) == Some(&']') {
                at += digits + 2;
                continue;
            }
        }
        kept.push(characters[at]);
        at += 1;
    }
    let (mut counts, mut number) = (HashMap::new(), String::new());
    for (at, &character) in kept.iter().enumerate() {
        let is_separator = matches!(character, ',' | '.' | '\x1c'..='\x1f') || character.is_whitespace();
        if is_digit(character) {
            number.push(character);
        } else if !(is_separator && !number.is_empty() && kept.get(at + 1).is_some_and(|&next| is_digit(next)))
            && !number.is_empty()
        {
            *counts.entry(std::mem::take(&mut number)).or_default() += 1;
        }
    }
    if !number.is_empty() {
        *counts.entry(number).or_default() += 1;
    }
    counts
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn folding_a_stretch_at_a_time_equals_folding_the_whole() {
        for text in [
            "Ｃａｆｅ\u{301} ﬁn",
            "\u{301}a",
            "한\u{1100}\u{1161}\u{11a8}글",
            "กำลัง น้ำ",
            "ΟΔΟΣ İstanbul",
            "e\u{323}\u{302}x",
        ] {
            let whole: String = text.nfkc().collect();
            let expected: Vec<u32> = whole
                .chars()
                .map(|character| character.to_lowercase().next().unwrap())
                .filter(|lower| lower.general_category_group() == GeneralCategoryGroup::Letter)
                .map(u32::from)
                .collect();
            assert_eq!(Folded::of(text).letters, expected, "{text}");
        }
    }

    #[test]
    fn capitals_and_small_letters_fold_alike() {
        let pairs = [
            ("ışık için", "IŞIK İÇİN"),
            ("οδός", "ΟΔΌΣ"),
            ("Μαΐου και ώρα", "ΜΑΪΟΥ ΚΑΙ ΩΡΑ"),
            ("Μάιος", "ΜΑΪΟΣ"),
            ("straße", "STRASSE"),
        ];
        for (small, capitals) in pairs {
            assert_eq!(Folded::of(small).letters, Folded::of(capitals).letters, "{small}");
        }
    }

    #[test]
    fn numbers_join_over_one_separator_and_skip_footnotes() {
        let counts = numbers("In 1,000 homes[12] of 3.5 m, 7, 8");
        assert_eq!(counts, HashMap::from(["1000", "35", "7", "8"].map(|number| (number.to_string(), 1))));
    }
}
