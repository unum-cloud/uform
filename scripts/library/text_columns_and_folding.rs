//! Text as the tools read it: columns where Arrow keeps them, with no cast and no copy; HTML
//! character references, as `&#39;` or `&eacute;`, read as the characters they name; and what of a
//! text is compared, its letters without case, spacing, marks and punctuation, and apart from them
//! its numbers.
//!
//! File: scripts/library/text_columns_and_folding.rs
//! Author: Ash Vardanian
//! Date: December 27, 2026

use std::collections::HashMap;
use std::ops::Range;

use anyhow::{Result, bail};
use arrow::array::{
    Array, ArrayRef, AsArray, LargeListArray, LargeStringArray, ListArray, StringArray, StringViewArray,
};
use arrow::datatypes::DataType;
use html_escape::NAMED_ENTITIES;
use unicode_normalization::char::canonical_combining_class;
use unicode_normalization::{IsNormalized, UnicodeNormalization, is_nfkc_quick};
use unicode_properties::{GeneralCategory, GeneralCategoryGroup, UnicodeGeneralCategory};

/// Every translator whose columns a shard may hold: its name in the tables, and the start of the
/// names of its columns.
pub const TRANSLATORS: [(&str, &str); 6] = [
    ("translategemma-27b", "translategemma27b"),
    ("hy-mt3-7b", "hymt3_7b"),
    ("deepseek-v4.1-flash", "deepseekv41flash"),
    ("inkling-2-small", "inkling2small"),
    ("translategemma-12b", "translategemma12b"),
    ("nllb-200-3.3b", "nllb3b"),
];
/// The places of the translators that still write.
pub const TRANSLATEGEMMA_27B: usize = 0;
pub const HY_MT3_7B: usize = 1;
pub const DEEPSEEK_V41_FLASH: usize = 2;
pub const INKLING_2_SMALL: usize = 3;

/// The texts of a column as Arrow stores them, borrowed. A dictionary is cast once per batch by
/// the caller.
pub enum TextColumn<'batch> {
    Narrow(&'batch StringArray),
    Wide(&'batch LargeStringArray),
    View(&'batch StringViewArray),
}

impl<'batch> TextColumn<'batch> {
    pub fn new(column: &'batch ArrayRef) -> Result<Self> {
        Ok(match column.data_type() {
            DataType::Utf8 => Self::Narrow(column.as_string::<i32>()),
            DataType::LargeUtf8 => Self::Wide(column.as_string::<i64>()),
            DataType::Utf8View => Self::View(column.as_string_view()),
            kind => bail!("a text column of {kind}"),
        })
    }

    pub fn is_valid(&self, at: usize) -> bool {
        match self {
            Self::Narrow(texts) => texts.is_valid(at),
            Self::Wide(texts) => texts.is_valid(at),
            Self::View(texts) => texts.is_valid(at),
        }
    }

    pub fn text(&self, at: usize) -> &'batch str {
        match self {
            Self::Narrow(texts) => texts.value(at),
            Self::Wide(texts) => texts.value(at),
            Self::View(texts) => texts.value(at),
        }
    }

    pub fn bytes(&self, at: usize) -> &'batch [u8] {
        self.text(at).as_bytes()
    }
}

/// The texts of each row of a column: its one string, or the strings of its list.
pub enum TextRows<'batch> {
    Single(TextColumn<'batch>),
    /// The strings of a `List`, between two of its offsets.
    Narrow(TextColumn<'batch>, &'batch ListArray),
    /// The strings of a `LargeList`.
    Wide(TextColumn<'batch>, &'batch LargeListArray),
}

impl<'batch> TextRows<'batch> {
    pub fn new(column: &'batch ArrayRef) -> Result<Self> {
        Ok(if let Some(lists) = column.as_list_opt::<i32>() {
            Self::Narrow(TextColumn::new(lists.values())?, lists)
        } else if let Some(lists) = column.as_list_opt::<i64>() {
            Self::Wide(TextColumn::new(lists.values())?, lists)
        } else {
            Self::Single(TextColumn::new(column)?)
        })
    }

    /// The strings that hold the row, and where its own lie in them, null ones too; a null list
    /// holds none.
    pub fn places(&self, row: usize) -> (&TextColumn<'batch>, Range<usize>) {
        match self {
            Self::Single(strings) => (strings, row..row + 1),
            Self::Narrow(strings, lists) if lists.is_valid(row) => {
                let offsets = lists.value_offsets();
                (strings, offsets[row] as usize..offsets[row + 1] as usize)
            }
            Self::Wide(strings, lists) if lists.is_valid(row) => {
                let offsets = lists.value_offsets();
                (strings, offsets[row] as usize..offsets[row + 1] as usize)
            }
            Self::Narrow(strings, _) | Self::Wide(strings, _) => (strings, 0..0),
        }
    }

    /// Fills `texts` with the strings of the row that are not null.
    pub fn row(&self, row: usize, texts: &mut Vec<&'batch str>) {
        let (strings, places) = self.places(row);
        texts.clear();
        texts.extend(places.filter(|&at| strings.is_valid(at)).map(|at| strings.text(at)));
    }
}

/// The longest name in the table, `CounterClockwiseContourIntegral`.
const LONGEST_NAME: usize = 31;
/// What numbers from 128 to 159 name in HTML: the characters of Windows-1252, which has five gaps.
const WINDOWS_1252: &str = "€\u{81}‚ƒ„…†‡ˆ‰Š‹Œ\u{8d}Ž\u{8f}\u{90}‘’“”•–—˜™š›œ\u{9d}žŸ";

/// What a reference names, given without its `&` and `;`, if it names any: the characters of a name
/// in the table, or the one character of a number, written into `buffer`.
fn html_entity<'buffer>(reference: &str, buffer: &'buffer mut [u8; 4]) -> Option<&'buffer str> {
    let Some(digits) = reference.strip_prefix('#') else {
        let at = NAMED_ENTITIES.binary_search_by(|(name, _)| (*name).cmp(reference.as_bytes())).ok()?;
        return Some(NAMED_ENTITIES[at].1);
    };
    let (digits, radix) = digits.strip_prefix(['x', 'X']).map_or((digits, 10), |digits| (digits, 16));
    // The parser would take a sign
    let number = digits.bytes().all(|digit| digit.is_ascii_hexdigit()).then(|| u32::from_str_radix(digits, radix))?;
    let character = match number.ok()? {
        number @ 128..160 => WINDOWS_1252.chars().nth(number as usize - 128)?,
        number => char::from_u32(number)?,
    };
    if character.is_control() && !matches!(character, '\t' | '\n' | '\r') {
        return None;
    }
    Some(character.encode_utf8(buffer))
}

/// Appends the text with its references read once, and says whether it had any.
pub fn decode_html_entities_into(text: &str, out: &mut String) -> bool {
    let had = decode_found_html_entities_into(text, out);
    if !had {
        out.push_str(text);
    }
    had
}

/// Appends the text with its references read once only where it has one, and says whether it had.
fn decode_found_html_entities_into(text: &str, out: &mut String) -> bool {
    let (mut copied, mut start, mut buffer) = (0, 0, [0; 4]);
    while let Some(at) = text[start..].find('&') {
        start += at + 1;
        let Some(length) = text.as_bytes()[start..].iter().take(LONGEST_NAME + 1).position(|&byte| byte == b';') else {
            continue;
        };
        let Some(characters) = html_entity(&text[start..][..length], &mut buffer) else { continue };
        out.push_str(&text[copied..start - 1]);
        out.push_str(characters);
        (copied, start) = (start + length + 1, start + length + 1);
    }
    if copied == 0 {
        return false;
    }
    out.push_str(&text[copied..]);
    true
}

/// Writes the text into `out` with its references read, and those that were escaped once more read
/// again through `once`; says whether the text had any.
pub fn decode_nested_html_entities_into(text: &str, out: &mut String, once: &mut String) -> bool {
    out.clear();
    if !decode_found_html_entities_into(text, out) {
        return false;
    }
    once.clear();
    if decode_found_html_entities_into(out, once) {
        std::mem::swap(out, once);
    }
    true
}

/// The text with its references read, or nothing if it has none. References that were escaped once
/// more, as `&amp;#39;`, are read too, and those that name no character stay.
pub fn decode_nested_html_entities(text: &str) -> Option<String> {
    let (mut read, mut once) = (String::new(), String::new());
    decode_nested_html_entities_into(text, &mut read, &mut once).then_some(read)
}

/// The texts with their references read as `decode_nested_html_entities` reads them, in the first
/// strings of `read`. `read` keeps its strings, one more than the texts, so a later call allocates
/// only for a longer text.
pub fn decode_all_nested_html_entities_into<'read>(texts: &[&str], read: &'read mut Vec<String>) -> &'read [String] {
    if read.len() <= texts.len() {
        read.resize_with(texts.len() + 1, String::new);
    }
    let (outs, spare) = read.split_at_mut(texts.len());
    for (text, out) in texts.iter().zip(outs) {
        if !decode_nested_html_entities_into(text, out, &mut spare[0]) {
            out.push_str(text);
        }
    }
    &read[..texts.len()]
}

const LETTER: u32 = 1 << 21;
const NUMBER: u32 = 1 << 22;
/// NFKC may change the character or join it to the one before.
const UNSTABLE: u32 = 1 << 23;
const CODE_POINT: u32 = LETTER - 1;
/// Capitals write it as two.
const SHARP_S: u32 = 'ß' as u32 | LETTER;
const SMALL_S: u32 = 's' as u32 | LETTER;

/// The lower case of every code point and its flags; small letters that share a capital are one.
/// A run builds it once and passes it to every `Folded`.
pub struct FoldTable(Vec<u32>);

impl FoldTable {
    pub fn new() -> Self {
        Self((0..=u32::from(char::MAX)).map(fold).collect())
    }
}

impl Default for FoldTable {
    fn default() -> Self {
        Self::new()
    }
}

fn fold(code_point: u32) -> u32 {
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
    u32::from(lower) | kind | if is_stable { 0 } else { UNSTABLE }
}

/// The text's letters after NFKC and lower case, and its letters and numbers together.
#[derive(Default)]
pub struct Folded {
    pub letters: Vec<u32>,
    pub letters_and_numbers: Vec<u32>,
}

impl Folded {
    pub fn of(text: &str, table: &FoldTable) -> Self {
        let mut folded = Self::default();
        folded.refill(text, table);
        folded
    }

    pub fn refill(&mut self, text: &str, table: &FoldTable) {
        self.letters.clear();
        self.letters_and_numbers.clear();
        let table = table.0.as_slice();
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
pub fn count_letters(text: &str, table: &FoldTable) -> usize {
    text.chars().filter(|&character| table.0[character as usize] & LETTER != 0).count()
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

/// The text of a post as shown: characters stand for their codes, and without `keeps_tags` a link
/// keeps only its text.
pub fn html_to_text(html: &str, keeps_tags: bool) -> String {
    let mut out = String::with_capacity(html.len());
    let (mut rest, mut buffer) = (html, [0; 4]);
    while let Some(at) = rest.find(['<', '&']) {
        out.push_str(&rest[..at]);
        rest = &rest[at..];
        let end = rest.find(if rest.starts_with('<') { '>' } else { ';' });
        let Some(end) = end.filter(|&end| rest.starts_with('<') || end <= 10) else {
            out.push_str(&rest[..1]);
            rest = &rest[1..];
            continue;
        };
        let name = &rest[1..end];
        if rest.starts_with('<') && keeps_tags {
            out.push_str(&rest[..=end]);
        } else if rest.starts_with('<') {
            out.push_str(if name == "p" { "\n" } else { "" });
        } else {
            match html_entity(name, &mut buffer) {
                Some(characters) => out.push_str(characters),
                None => out.push_str(&rest[..=end]),
            }
        }
        rest = &rest[end + 1..];
    }
    out + rest
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use arrow::buffer::{NullBuffer, OffsetBuffer};
    use arrow::datatypes::Field;

    use super::*;

    fn rows(column: &ArrayRef) -> Vec<Vec<&str>> {
        let (rows, mut texts) = (TextRows::new(column).unwrap(), Vec::new());
        (0..column.len())
            .map(|row| {
                rows.row(row, &mut texts);
                texts.clone()
            })
            .collect()
    }

    #[test]
    fn every_layout_reads_alike() {
        let texts = vec![Some("Felixstowe"), None, Some("dock")];
        let narrow: ArrayRef = Arc::new(StringArray::from(texts.clone()));
        let wide: ArrayRef = Arc::new(LargeStringArray::from(texts.clone()));
        let view: ArrayRef = Arc::new(StringViewArray::from(texts));
        for column in [narrow, wide, view] {
            assert_eq!(rows(&column), [vec!["Felixstowe"], vec![], vec!["dock"]], "{}", column.data_type());
        }
    }

    #[test]
    fn a_list_row_holds_its_strings_but_the_null_ones() {
        // The null list's slot spans a string, which Arrow allows.
        let values: ArrayRef =
            Arc::new(StringArray::from(vec![Some("Orwell"), None, Some("river"), Some("hidden"), Some("sea")]));
        let element = Arc::new(Field::new("item", DataType::Utf8, true));
        let nulls = Some(NullBuffer::from(vec![true, false, true]));
        let column: ArrayRef =
            Arc::new(ListArray::new(element, OffsetBuffer::new(vec![0, 3, 4, 5].into()), values, nulls));
        assert_eq!(rows(&column), [vec!["Orwell", "river"], vec![], vec!["sea"]]);
    }

    #[test]
    fn references_read_as_the_characters_they_name() {
        let text = "R & D &amp; caf&eacute; d&#39;un &#147;&#x3E;&#148; &amp;#39;";
        assert_eq!(decode_nested_html_entities(text).unwrap(), "R & D & café d'un “>” '");
    }

    #[test]
    fn what_names_no_character_stays() {
        assert_eq!(decode_nested_html_entities("a && b; ?x=1&copy=2 km&sp2; &#0; &#xD800; &#129; &#+39;"), None);
    }

    #[test]
    fn a_row_reads_as_its_texts_do_and_keeps_its_strings() {
        let mut read = Vec::new();
        assert_eq!(decode_all_nested_html_entities_into(&["caf&eacute;", "d&amp;#39;un"], &mut read), ["café", "d'un"]);
        assert_eq!(decode_all_nested_html_entities_into(&["R & D"], &mut read), ["R & D"]);
        assert_eq!(read.len(), 3);
    }

    #[test]
    fn folding_a_stretch_at_a_time_equals_folding_the_whole() {
        let table = FoldTable::new();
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
            assert_eq!(Folded::of(text, &table).letters, expected, "{text}");
        }
    }

    #[test]
    fn capitals_and_small_letters_fold_alike() {
        let table = FoldTable::new();
        let pairs = [
            ("ışık için", "IŞIK İÇİN"),
            ("οδός", "ΟΔΌΣ"),
            ("Μαΐου και ώρα", "ΜΑΪΟΥ ΚΑΙ ΩΡΑ"),
            ("Μάιος", "ΜΑΪΟΣ"),
            ("straße", "STRASSE"),
        ];
        for (small, capitals) in pairs {
            assert_eq!(Folded::of(small, &table).letters, Folded::of(capitals, &table).letters, "{small}");
        }
    }

    #[test]
    fn numbers_join_over_one_separator_and_skip_footnotes() {
        let counts = numbers("In 1,000 homes[12] of 3.5 m, 7, 8");
        assert_eq!(counts, HashMap::from(["1000", "35", "7", "8"].map(|number| (number.to_string(), 1))));
    }

    #[test]
    fn a_post_reads_as_html_to_text() {
        let html = "I&#x27;m at <a href=\"https:&#x2F;&#x2F;example.org\">the site</a> &amp; R&D; a &lt; b<p>Next";
        assert_eq!(html_to_text(html, false), "I'm at the site & R&D; a < b\nNext");
        assert_eq!(html_to_text("&lt;?php if ($a <b> $c) ?&gt;", true), "<?php if ($a <b> $c) ?>");
    }

    #[test]
    fn a_post_reads_its_references_as_captions_do() {
        let html = "&#150;&nbsp;&hellip; &#0; &#xD800; &#+39;";
        assert_eq!(html_to_text(html, false), "–\u{a0}… &#0; &#xD800; &#+39;");
    }
}
