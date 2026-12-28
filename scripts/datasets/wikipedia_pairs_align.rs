//! Leads about one subject in several languages, laid side by side.
//!
//! File: scripts/datasets/wikipedia_pairs_align.rs
//! Author: Ash Vardanian
//! Date: December 27, 2026

use rayon::prelude::*;
use stringzilla::hash_with_seed;

use crate::wikipedia_pairs_leads::Leads;

/// Languages of one subject side by side, few enough to leave a batch mostly unrelated pairs.
const LANGUAGES_TOGETHER: usize = 8;

/// The wiki of a lead and its place among the wiki's leads.
pub type Place = (u16, u32);

fn draw(item: u32, salt: u64) -> u64 {
    hash_with_seed(item.to_le_bytes(), salt)
}

/// Up to `rows` leads, from the subjects most editions cover, in groups of up to eight languages.
///
/// A loader reads whole row groups, so only rows laid together can meet in a batch. The subjects
/// covered most hold about as many leads of a small language as of a large one, and no lead is
/// taken twice.
pub fn arrange(editions: &[Option<Leads>], rows: usize) -> Vec<Place> {
    let mut leads: Vec<(u32, Place)> = Vec::new();
    for (wiki, edition) in editions.iter().enumerate() {
        let Some(edition) = edition else { continue };
        let named = edition.by_page.iter().enumerate().filter(|(_, lead)| lead.item != 0 && !lead.is_held_out);
        leads.extend(named.map(|(at, lead)| (lead.item, (wiki as u16, at as u32))));
    }
    leads.par_sort_unstable();
    leads.dedup_by_key(|lead| (lead.0, lead.1.0));
    let mut subjects: Vec<_> = leads.chunk_by(|a, b| a.0 == b.0).filter(|same| same.len() > 1).collect();
    subjects.par_sort_by_key(|same| (std::cmp::Reverse(same.len()), draw(same[0].0, 0)));
    let mut taken = 0;
    let mut groups: Vec<(u64, Vec<Place>)> = Vec::new();
    for same in subjects {
        if taken >= rows {
            break;
        }
        taken += same.len();
        let mut places: Vec<Place> = same.iter().map(|&(_, place)| place).collect();
        places.sort_by_key(|place| draw(same[0].0, 1 + u64::from(place.0)));
        let count = places.len().div_ceil(LANGUAGES_TOGETHER);
        for part in 0..count {
            // Even parts, so that nine languages make five and four instead of leaving one alone.
            let range = part * places.len() / count..(part + 1) * places.len() / count;
            groups.push((draw(same[0].0, u64::MAX - part as u64), places[range].to_vec()));
        }
    }
    groups.par_sort_unstable();
    groups.into_iter().flat_map(|(_, places)| places).take(rows).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::wikipedia_pairs_leads::LeadWriter;

    #[test]
    fn a_subject_in_many_languages_is_split_into_even_groups() {
        let folder = std::env::temp_dir().join(format!("wikipedia-pairs-align-{}", std::process::id()));
        std::fs::create_dir_all(&folder).unwrap();
        let edition = |wiki: u128| {
            let mut writer = LeadWriter::new(&folder.join(wiki.to_string())).unwrap();
            for page in 0..20_u128 {
                let covers = page != 7 || wiki < 9;
                writer
                    .push(wiki << 112 | page << 80, if covers { page as u32 + 1 } else { 0 }, false, "title", "text")
                    .unwrap();
            }
            Some(writer.finish().unwrap())
        };
        let editions: Vec<_> = (0..10).map(edition).collect();
        let places = arrange(&editions, usize::MAX);
        std::fs::remove_dir_all(&folder).unwrap();
        assert_eq!(places.len(), 199);
        let groups: Vec<_> = places.chunk_by(|a, b| a.1 == b.1).collect();
        assert!(groups.iter().all(|group| (4..=8).contains(&group.len())), "subjects take turns");
        assert_eq!(groups.iter().filter(|group| group[0].1 == 7).map(|group| group.len()).sum::<usize>(), 9);
    }
}
