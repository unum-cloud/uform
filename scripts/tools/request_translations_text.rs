//! Which English captions of a picture or a clip are worth translating, and how a long one is cut.
//!
//! Spaces, words and letters are Python's, since a Python script picked the captions translated so
//! far. Unlike there, a clip whose captions are all too long is not left out.
//!
//! File: scripts/tools/request_translations_text.rs
//! Author: Ash Vardanian
//! Date: December 27, 2026

use std::collections::HashSet;
use std::sync::LazyLock;

use regex::Regex;
use unicode_properties::{GeneralCategoryGroup, UnicodeGeneralCategory};

/// In bytes; a longer text is cut and a shorter one is left out.
const LONGEST: usize = 200;
const SHORTEST: usize = 12;

/// Openings such as "This image shows".
static LEAD: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(concat!(
        r"(?i)^(?:(?:this|the|an?) (?:[\w-]+ ){0,3}?(?:image|photo|photograph|picture|video|clip)s? ",
        r"(?:is (?:of|an? (?:[\w-]+ ){0,3}?(?:image|photo|photograph|picture|view|shot) of)|shows?|showing|depicts?|",
        r"depicting|features?|featuring|captures?|capturing|displays?|presents?|showcases?|of)",
        r"|this is an? (?:[\w-]+,? ){0,4}?(?:image|photo|photograph|picture|view|shot) of) ",
    ))
    .unwrap()
});
static NOISE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?i)https?:|www\.|\.(?:com|jpe?g|png|gif)\b|[#@_|<>{}\[\]\\]|\u{fffd}").unwrap());
const ENGLISH_WORDS: [&str; 26] = [
    "the", "a", "an", "of", "and", "with", "in", "on", "at", "is", "are", "to", "from", "for", "by", "its", "his",
    "her", "their", "this", "that", "near", "over", "under", "into", "two",
];
const CLAUSE_WORDS: [&str; 7] = ["while", "with", "against", "under", "near", "beside", "surrounded"];

/// Words of moving, of direction and of order; two more have a condition on what follows.
static MOTION: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(concat!(
        r"(?i)\b(?:",
        r"(?:walk|jump|turn|climb|crawl|crash|kick|pull|push|lift|lower|pour|roll|flip|bend|lean|reach|follow|approach|",
        r"enter|exit|return|fall|throw|toss|march|leap|swing|drift|sail|row|spray|spill|pass|land|pick|open|rais|",
        r"danc|slid|rotat|rid|driv|chas|arriv|leav|mov|dic|wav|shak|bounc|dodg|skat|smash|stack|unload|load|",
        r"collid|overtak|merg|swerv|accelerat|brak|revers|circl|spread|stir|whisk|unfold|fold|peel|twist|wip|sprint|",
        r"stumbl|tumbl|div|juggl|dribbl|catch|hit|zoom|tilt|rush|flee|escap|transition)(?:e?s|ed|d|ing|e)?",
        r"|pann(?:ed|ing)|(?:camera|it|shot|view) pans",
        r"|run(?:s|ning)?|ran|swim(?:s|ming)?|swam|spin(?:s|ning)?|spun|chop(?:s|ping|ped)?|drop(?:s|ping|ped)?",
        r"|grab(?:s|bing|bed)?|stop(?:s|ping|ped)?|step(?:s|ping|ped)?|flip(?:s|ping|ped)|hop(?:s|ping|ped)?",
        r"|cut(?:s|ting)?|put(?:s|ting)?|tak(?:es|ing)|took|fl(?:y|ies|ew|ying)|threw|caught|fell|rode|drove|slid|swung",
        r"|(?:sit|sat|stand|stood|get|got|lay|lie|bend|kneel)s?(?:ting|ing)? (?:up|down|out|off)",
        r"|towards?|away|forwards?|backwards?|upwards?|downwards?|sideways|across|into|onto|out of|through|past|",
        r"left to right|right to left|(?:to|from) the (?:left|right)|clockwise|around|along",
        r"|then|after|afterwards|before|until|begins?|starts?|started|finally|first|again|back and forth|",
        r"continues?|finish(?:es|ed)?|as (?:he|she|they|it|the)",
        r")\b",
    ))
    .unwrap()
});
static CLOSING: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"(?i)\b(?:clos|plac)(?:es|ed|ing)\b").unwrap());
static NEXT: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"(?i)\bnext\b").unwrap());

fn is_space(letter: char) -> bool {
    letter.is_whitespace() || ('\x1c'..='\x1f').contains(&letter)
}

fn is_letter(letter: char) -> bool {
    if letter.is_ascii() {
        letter.is_ascii_alphabetic()
    } else {
        letter.general_category_group() == GeneralCategoryGroup::Letter
    }
}

fn is_word(letter: char) -> bool {
    letter == '_' || is_letter(letter) || letter.is_numeric()
}

fn words(text: &str) -> impl Iterator<Item = &str> {
    text.split(is_space).filter(|word| !word.is_empty())
}

fn join_words(text: &str) -> String {
    words(text).collect::<Vec<_>>().join(" ")
}

fn fits(text: &str) -> bool {
    (SHORTEST..LONGEST).contains(&text.len()) && text.contains(' ')
}

pub fn speaks_of_motion(text: &str) -> bool {
    MOTION.is_match(text)
        || CLOSING.find_iter(text).any(|found| !text[found.end()..].starts_with('-'))
        || NEXT
            .find_iter(text)
            .any(|found| !text[found.end()..].get(..3).is_some_and(|following| following.eq_ignore_ascii_case(" to")))
}

/// Whether a caption is usable English; one of a multilingual set must also hold two function
/// words.
fn is_english(text: &str, is_multilingual: bool) -> bool {
    let (mut characters, mut letters, mut plain) = (0, 0, 0);
    for letter in text.chars() {
        characters += 1;
        if is_letter(letter) {
            letters += 1;
            plain += letter.is_ascii() as usize;
        }
    }
    if (plain as f64) / (letters.max(1) as f64) < 0.95
        || (letters as f64) < 0.6 * characters as f64
        || NOISE.is_match(text)
    {
        return false;
    }
    let text = text.to_lowercase();
    !is_multilingual || words(&text).filter(|word| ENGLISH_WORDS.contains(word)).collect::<HashSet<_>>().len() >= 2
}

/// Whether the text ends in an abbreviation of up to three letters, such as "Dr.".
fn ends_in_abbreviation(text: &str) -> bool {
    let Some(text) = text.strip_suffix('.') else { return false };
    let small = text.bytes().rev().take(2).take_while(u8::is_ascii_lowercase).count();
    let mut before = text[..text.len() - small].chars().rev();
    before.next().is_some_and(|letter| letter.is_ascii_uppercase()) && !before.next().is_some_and(is_word)
}

fn first_sentence(text: &str) -> &str {
    let mut before = None;
    for (at, letter) in text.char_indices() {
        let rest = &text[at..];
        let spaces = &rest[..rest.find(|letter| !is_space(letter)).unwrap_or(rest.len())];
        if spaces.contains('\n') {
            return &text[..at];
        }
        let is_ended = matches!(before, Some('.' | '!' | '?'))
            && (!spaces.is_empty() || rest.strip_prefix(['"', '\'']).is_some_and(|rest| rest.starts_with(is_space)));
        if is_ended && !ends_in_abbreviation(&text[..at]) {
            return &text[..at];
        }
        before = Some(letter);
    }
    text
}

/// The text up to the last clause that fits, or nothing.
fn cut_at_clause(text: &str) -> &str {
    let (mut at, mut end) = (0, 0);
    while at < LONGEST {
        let mut letters = text[at..].chars();
        let Some(letter) = letters.next() else { break };
        let rest = letters.as_str();
        let length = if matches!(letter, ',' | ';' | ':') && rest.starts_with(is_space) {
            letter.len_utf8() + rest.chars().next().unwrap().len_utf8()
        } else if is_space(letter)
            && let Some(following) = rest.strip_prefix(['-', '–', '—'])
            && following.starts_with(is_space)
        {
            letter.len_utf8() + rest.len() - following.len() + following.chars().next().unwrap().len_utf8()
        } else if is_space(letter)
            && CLAUSE_WORDS.iter().any(|word| rest.strip_prefix(word).is_some_and(|rest| rest.starts_with(is_space)))
        {
            letter.len_utf8()
        } else {
            at += letter.len_utf8();
            continue;
        };
        end = at;
        at += length;
    }
    &text[..end]
}

/// The first sentence of a description without its "This image shows", cut if it is long.
fn shorten(description: &str) -> Option<String> {
    let text = first_sentence(description.trim_matches(is_space));
    let mut rest = match LEAD.find(text) {
        Some(lead) => &text[lead.end()..],
        None => text,
    };
    if rest.len() == text.len()
        && let Some((lead, following)) = text.split_at_checked("this is ".len())
        && lead.eq_ignore_ascii_case("this is ")
        && ["a ", "an ", "the "]
            .iter()
            .any(|article| following.get(..article.len()).is_some_and(|start| start.eq_ignore_ascii_case(article)))
    {
        rest = following;
    }
    let text = join_words(rest);
    let mut text = text.trim_matches(['"', '\'', '*', ' ']);
    if text.len() >= LONGEST {
        text = cut_at_clause(text);
    }
    if text.len() < SHORTEST || !text.contains(' ') {
        return None;
    }
    let mut letters = text.chars();
    let first = letters.next()?;
    Some(first.to_uppercase().chain(letters.as_str().chars()).collect())
}

/// The English of a caption that joins several languages, each after its name, or the caption
/// itself; nothing if it names only others.
fn english_part(text: &str) -> Option<&str> {
    const NAME: &str = "English: ";
    for (at, _) in text.match_indices(NAME) {
        let part = &text[at + NAME.len()..];
        let Some(first) = part.chars().next() else { continue };
        if text[..at].chars().next_back().is_some_and(is_word) {
            continue;
        }
        let end = part[first.len_utf8()..].char_indices().map(|(end, letter)| (end + first.len_utf8(), letter)).find(
            |&(end, letter)| {
                let rest = &part[end..];
                let name = &rest[letter.len_utf8()..];
                rest == "\n" || is_space(letter) && starts_with_name(name)
            },
        );
        return Some(end.map_or(part, |(end, _)| &part[..end]));
    }
    (!starts_with_name(text)).then_some(text)
}

/// Whether the text starts with a word, a colon and a space.
fn starts_with_name(text: &str) -> bool {
    let rest = text.trim_start_matches(is_word);
    rest.len() < text.len() && rest.starts_with(": ")
}

/// Sentence case for a text in capitals.
fn lower_capitals(text: String) -> String {
    if !text.chars().any(char::is_uppercase) || text.chars().any(char::is_lowercase) {
        return text;
    }
    let mut letters = text.chars();
    let first = letters.next().into_iter().flat_map(char::to_uppercase);
    first.chain(letters.as_str().to_lowercase().chars()).collect()
}

/// The short English originals of a picture, or without them the start of its first description
/// that has one.
pub fn picture_texts(originals: &[&str], descriptions: &[&str], is_multilingual: bool) -> Vec<String> {
    let texts: Vec<_> = originals
        .iter()
        .filter(|text| !text.is_empty())
        .filter_map(|text| if is_multilingual { english_part(text) } else { Some(text) })
        .filter(|text| is_english(text, is_multilingual))
        .map(join_words)
        .filter(|text| fits(text))
        .collect();
    let described = || descriptions.iter().filter_map(|text| shorten(text)).find(|text| is_english(text, false));
    let texts = if texts.is_empty() { described().into_iter().collect() } else { texts };
    texts.into_iter().map(lower_capitals).collect()
}

/// The short English captions of a clip, each once, or without them the start of its first long
/// caption that has one.
pub fn clip_texts(captions: &[&str]) -> Vec<String> {
    let mut known = HashSet::new();
    let texts: Vec<_> = captions
        .iter()
        .map(|text| text.trim_matches(is_space))
        .filter(|text| fits(text) && is_english(text, false))
        .map(join_words)
        .filter(|text| known.insert(text.clone()))
        .collect();
    let long = captions.iter().filter(|text| text.len() >= LONGEST);
    let start = || long.filter_map(|text| shorten(text)).find(|text| is_english(text, false));
    let texts = if texts.is_empty() { start().into_iter().collect() } else { texts };
    texts.into_iter().map(lower_capitals).collect()
}

/// Why none of a row's captions is usable, judged by the first.
pub fn why_unusable(captions: &[&str], is_multilingual: bool) -> &'static str {
    let Some(caption) = captions.iter().find(|text| !text.is_empty()) else { return "no English caption" };
    let english = if is_multilingual { english_part(caption) } else { Some(*caption) };
    match english {
        Some(text) if NOISE.is_match(text) => "an address, a file name or markup",
        Some(text) if is_english(text, is_multilingual) && text.len() >= LONGEST => "too long",
        Some(text) if is_english(text, is_multilingual) => "too short",
        _ => "not English",
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_description_loses_its_lead_and_its_later_sentences() {
        let text = "This close-up photo shows a man, Dr. Smith, at a desk. He reads.";
        assert_eq!(shorten(text).as_deref(), Some("A man, Dr. Smith, at a desk."));
        assert_eq!(shorten("This is the old harbour.\nBoats").as_deref(), Some("The old harbour."));
    }

    #[test]
    fn a_long_sentence_ends_at_the_last_clause_that_fits() {
        let start = format!("A street{}", " of small houses".repeat(10));
        let text = format!("{start}, with trees and {}", "tall lamps ".repeat(10));
        assert_eq!(shorten(&text).unwrap(), start);
        assert_eq!(shorten(&"long ".repeat(60)), None);
    }

    #[test]
    fn a_caption_in_several_languages_gives_its_english() {
        assert_eq!(
            english_part("Deutsch: Ein Hafen English: A harbour at night Français: Un port"),
            Some("A harbour at night")
        );
        assert_eq!(english_part("Deutsch: Ein Hafen"), None);
        assert_eq!(english_part("A harbour"), Some("A harbour"));
    }

    #[test]
    fn next_to_and_close_cropped_are_not_motion() {
        assert!(!speaks_of_motion("a cup next to a closed-off door"));
        assert!(speaks_of_motion("the next car"));
        assert!(speaks_of_motion("a door closes"));
    }

    #[test]
    fn a_clip_with_only_long_captions_gives_the_first_sentence_of_one() {
        let long = format!("The video depicts two men in an elevator. {}", "One of them sits. ".repeat(12));
        assert_eq!(clip_texts(&[&long]), ["Two men in an elevator."]);
        assert_eq!(clip_texts(&[&long, "A man sits down."]), ["A man sits down."]);
    }

    #[test]
    fn a_row_without_a_usable_caption_says_why() {
        assert_eq!(why_unusable(&[], false), "no English caption");
        assert_eq!(why_unusable(&["Figurine by <PERSON>"], false), "an address, a file name or markup");
        assert_eq!(why_unusable(&["Deutsch: Ein Hafen"], true), "not English");
    }
}
