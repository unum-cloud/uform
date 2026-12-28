//! Reads HTML character references, as `&#39;` or `&eacute;`, as the characters they name.
//!
//! File: scripts/library/character_references.rs
//! Author: Ash Vardanian
//! Date: December 27, 2026

use html_escape::NAMED_ENTITIES;

/// The longest name in the table, `CounterClockwiseContourIntegral`.
const LONGEST_NAME: usize = 31;
/// What numbers from 128 to 159 name in HTML: the characters of Windows-1252, which has five gaps.
const WINDOWS_1252: &str = "€\u{81}‚ƒ„…†‡ˆ‰Š‹Œ\u{8d}Ž\u{8f}\u{90}‘’“”•–—˜™š›œ\u{9d}žŸ";

/// The characters that a reference names, given without its `&` and `;`, if it names any.
fn find(reference: &str) -> Option<String> {
    let Some(digits) = reference.strip_prefix('#') else {
        let at = NAMED_ENTITIES.binary_search_by(|(name, _)| (*name).cmp(reference.as_bytes())).ok()?;
        return Some(NAMED_ENTITIES[at].1.into());
    };
    let (digits, radix) = digits.strip_prefix(['x', 'X']).map_or((digits, 10), |digits| (digits, 16));
    // The parser would take a sign
    let number = digits.bytes().all(|digit| digit.is_ascii_hexdigit()).then(|| u32::from_str_radix(digits, radix))?;
    let character = match number.ok()? {
        number @ 128..160 => WINDOWS_1252.chars().nth(number as usize - 128)?,
        number => char::from_u32(number)?,
    };
    (!character.is_control() || matches!(character, '\t' | '\n' | '\r')).then(|| character.into())
}

fn read_once(text: &str) -> Option<String> {
    let mut read = String::new();
    let (mut copied, mut start) = (0, 0);
    while let Some(at) = text[start..].find('&') {
        start += at + 1;
        let length = text.as_bytes()[start..].iter().take(LONGEST_NAME + 1).position(|&byte| byte == b';');
        if let Some((end, characters)) =
            length.and_then(|length| Some((start + length, find(&text[start..][..length])?)))
        {
            read.push_str(&text[copied..start - 1]);
            read.push_str(&characters);
            (copied, start) = (end + 1, end + 1);
        }
    }
    (copied > 0).then(|| read + &text[copied..])
}

/// The text with its references read, or nothing if it has none. References that were escaped once
/// more, as `&amp;#39;`, are read too, and those that name no character stay.
pub fn read(text: &str) -> Option<String> {
    let once = read_once(text)?;
    Some(read_once(&once).unwrap_or(once))
}

#[cfg(test)]
mod tests {
    use super::read;

    #[test]
    fn references_read_as_the_characters_they_name() {
        let text = "R & D &amp; caf&eacute; d&#39;un &#147;&#x3E;&#148; &amp;#39;";
        assert_eq!(read(text).unwrap(), "R & D & café d'un “>” '");
    }

    #[test]
    fn what_names_no_character_stays() {
        assert_eq!(read("a && b; ?x=1&copy=2 km&sp2; &#0; &#xD800; &#129; &#+39;"), None);
    }
}
