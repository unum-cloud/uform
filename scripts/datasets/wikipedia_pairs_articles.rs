//! An article's sections as retrieval rows: what counts as prose, where a passage ends, what repels
//! it.
//!
//! File: scripts/datasets/wikipedia_pairs_articles.rs
//! Author: Ash Vardanian
//! Date: December 27, 2026

use stringzilla::hash_with_seed;

/// The row width of the model, less the prefix every passage gets.
pub const PASSAGE_BYTES: usize = 4096 - "passage: ".len();
const OTHER_SECTIONS: usize = 2;

/// The least prose of a section and of an article, in bytes.
#[derive(Clone, Copy)]
pub struct Floors {
    pub section: usize,
    pub article: usize,
}

impl Floors {
    /// Small editions keep shorter texts, since most of their articles are short.
    pub fn for_edition(documents: usize) -> Self {
        if documents < 10_000 { Self { section: 60, article: 60 } } else { Self { section: 200, article: 400 } }
    }
}

#[derive(Clone, Copy)]
pub struct Section<'a> {
    pub heading: &'a str,
    /// The number of `#` before the heading, zero for the lead.
    pub level: u8,
    pub text: &'a str,
}

pub struct SectionRow {
    /// The section's place in the article, zero for the lead.
    pub section: u16,
    pub query: String,
    pub passage: String,
    pub other_sections: Vec<String>,
}

fn ends_sentence(letter: char) -> bool {
    matches!(letter, '.' | '!' | '?' | '…' | '؟' | '۔' | '।' | '॥' | '။' | '።' | '։' | '។' | '།' | '。' | '！' | '？')
}

/// The end of the last sentence, where a Latin stop needs a space after it, unlike a Chinese one.
fn last_sentence_end(text: &str) -> usize {
    let mut following = Some(' ');
    for (at, letter) in text.char_indices().rev() {
        let is_wide = matches!(letter, '。' | '！' | '？');
        if ends_sentence(letter) && (is_wide || following.is_none_or(char::is_whitespace)) {
            return at + letter.len_utf8();
        }
        following = Some(letter);
    }
    0
}

/// The text up to its last paragraph end that fits, else its last sentence end, else its last word.
pub fn cut(text: &str) -> &str {
    if text.len() <= PASSAGE_BYTES {
        return text;
    }
    let head = &text[..text.floor_char_boundary(PASSAGE_BYTES)];
    [head.rfind('\n').unwrap_or(0), last_sentence_end(head), head.rfind(' ').unwrap_or(0)]
        .into_iter()
        .find(|end| end * 2 > head.len())
        .map_or(head, |end| head[..end].trim_end())
}

pub fn is_list_item(line: &str) -> bool {
    let line = line.trim_start();
    let marked = line.strip_prefix(['-', '*', '+', '•']).or_else(|| {
        let rest = line.trim_start_matches(char::is_numeric);
        (rest.len() < line.len()).then(|| rest.strip_prefix(['.', ')'])).flatten()
    });
    marked.is_some_and(|rest| rest.starts_with(char::is_whitespace))
}

pub fn is_table_row(line: &str) -> bool {
    line.trim_start().starts_with('|') || line.trim_end().ends_with('|')
}

fn is_footnote(line: &str) -> bool {
    let line = line.trim_start();
    let numbered = line.trim_start_matches(char::is_numeric);
    let rest = if numbered.len() < line.len() { numbered.strip_prefix('.').unwrap_or(line) } else { line };
    rest.trim_start().starts_with(['↑', '^'])
}

/// Copies a line without its footnote marks, such as `[3]` and `[note 1]`.
fn push_without_marks(line: &str, out: &mut String) {
    let mut rest = line;
    while let Some(open) = rest.find('[') {
        let inside = &rest[open + 1..];
        let name =
            inside.char_indices().take(13).find(|(_, letter)| letter.is_numeric() || matches!(letter, '[' | ']'));
        let number = name.map_or("", |(at, _)| &inside[at..]);
        let after = number.trim_start_matches(char::is_numeric);
        let digits = number[..number.len() - after.len()].chars().count();
        out.push_str(&rest[..open]);
        if (1..=3).contains(&digits) && after.starts_with(']') {
            rest = &after[1..];
        } else {
            out.push('[');
            rest = inside;
        }
    }
    out.push_str(rest);
}

/// A section's text without its heading, tables and footnotes, or nothing when it is brief or
/// mostly a list.
pub fn prose(section: Section, floors: Floors) -> Option<String> {
    let (mut kept, mut listed) = (String::with_capacity(section.text.len().min(2 * PASSAGE_BYTES)), 0);
    let body =
        section.text.strip_prefix('#').map_or(section.text, |rest| rest.split_once('\n').map_or("", |halves| halves.1));
    let mut clean = String::new();
    for line in body.lines().filter(|line| !is_table_row(line) && !is_footnote(line)) {
        clean.clear();
        push_without_marks(line, &mut clean);
        let clean = clean.trim();
        // A page's edit links and image captions come before the first sentence of its lead.
        let is_remnant = section.level == 0 && kept.is_empty() && clean.len() < 100 && last_sentence_end(clean) == 0;
        if clean.is_empty() || is_remnant && floors.section >= 100 {
            continue;
        }
        listed += if is_list_item(clean) { clean.len() } else { 0 };
        if !kept.is_empty() {
            kept.push('\n');
        }
        kept.push_str(clean);
    }
    let told = kept.len() - listed;
    if told < floors.section || told < listed {
        return None;
    }
    kept.truncate(cut(&kept).len());
    Some(kept)
}

/// The headings from the outermost one down to each section, as indices.
fn paths(sections: &[Section]) -> Vec<Vec<usize>> {
    let mut open: Vec<usize> = Vec::new();
    let descend = |at: usize| {
        open.retain(|&above| sections[above].level < sections[at].level);
        open.push(at);
        open.clone()
    };
    (0..sections.len()).map(descend).collect()
}

/// Every section of an article as a row, the lead first and the others in the order of a hash.
///
/// The lead answers a bare title, and has no negatives, since a title fits every section. The
/// others never take the lead, a neighbour, or a section above or below theirs, which tell parts of
/// the same story.
pub fn section_rows(title: &str, sections: &[Section], proses: &[Option<String>], seed: u64) -> Vec<SectionRow> {
    let paths = paths(sections);
    let mut others: Vec<usize> = (0..sections.len())
        .filter(|&at| proses[at].is_some() && sections[at].level > 0 && !sections[at].heading.is_empty())
        .collect();
    others.sort_by_key(|&at| hash_with_seed((at as u64).to_le_bytes(), seed));
    let text = |at: usize| proses[at].as_deref().unwrap_or_default();
    let mut rows = Vec::new();
    if sections.first().is_some_and(|lead| lead.level == 0) && !text(0).is_empty() {
        let (query, passage) = (title.to_string(), text(0).to_string());
        rows.push(SectionRow { section: 0, query, passage, other_sections: Vec::new() });
    }
    for (turn, &at) in others.iter().enumerate() {
        let is_apart = |&other: &usize| {
            other.abs_diff(at) > 1
                && !paths[at].contains(&other)
                && !paths[other].contains(&at)
                && text(other) != text(at)
        };
        // Each row looks on from its own turn, so that an article's negatives are not all the same
        // two.
        let following = others[turn..].iter().chain(&others[..turn]).copied();
        let headings = paths[at].iter().filter(|&&step| sections[step].level > 0).map(|&step| sections[step].heading);
        rows.push(SectionRow {
            section: at as u16,
            query: std::iter::once(title).chain(headings).collect::<Vec<_>>().join(": "),
            passage: text(at).to_string(),
            other_sections: following.filter(is_apart).take(OTHER_SECTIONS).map(|at| text(at).into()).collect(),
        });
    }
    rows
}

#[cfg(test)]
mod tests {
    use super::*;

    const FLOORS: Floors = Floors { section: 20, article: 20 };

    fn section(level: u8, heading: &'static str, text: &'static str) -> Section<'static> {
        Section { heading, level, text }
    }

    #[test]
    fn prose_leaves_out_tables_footnotes_and_lists() {
        let mixed = section(
            2,
            "History",
            "## History\nThe mill was built in 1820.[3][note 1]\n| a | b |\n1. ↑ Smith 1990\n- one\n",
        );
        assert_eq!(prose(mixed, FLOORS).as_deref(), Some("The mill was built in 1820.\n- one"));
        assert_eq!(
            prose(section(2, "Films", "## Films\nHis films are:\n- The first film\n- The second film\n"), FLOORS),
            None
        );
    }

    #[test]
    fn a_long_passage_ends_with_a_sentence() {
        let sentence = "これは長い記事の一文である。";
        let passage = sentence.repeat(200);
        let kept = cut(&passage);
        assert!(kept.len() <= PASSAGE_BYTES && kept.len() + sentence.len() > PASSAGE_BYTES);
        assert!(kept.ends_with('。'));
    }

    #[test]
    fn other_sections_are_never_the_lead_a_neighbour_or_a_relative() {
        let sections = [
            section(0, "", "lead"),
            section(2, "Life", "life"),
            section(3, "Youth", "youth"),
            section(3, "Age", "age"),
            section(2, "Work", "work"),
            section(2, "Death", "death"),
        ];
        let proses: Vec<_> = sections.iter().map(|section| Some(section.text.to_string())).collect();
        for seed in 0..64 {
            for row in section_rows("Ada", &sections, &proses, seed) {
                let others: Vec<_> = row.other_sections.iter().map(String::as_str).collect();
                assert!(!others.contains(&"lead"));
                match row.query.as_str() {
                    "Ada" => assert!(others.is_empty()),
                    "Ada: Life" => assert!(others.iter().all(|other| ["work", "death"].contains(other))),
                    "Ada: Life: Age" => assert_eq!(others, ["death"]),
                    _ => {}
                }
            }
        }
    }
}
