//! Writes the three sets of pairs.
//!
//! File: scripts/data/wikipedia_pairs_export.rs
//! Author: Ash Vardanian
//! Date: December 27, 2026

use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};
use std::time::Instant;

use rayon::prelude::*;
use stringzilla::hash;

use crate::Failure;
use crate::wikipedia_pairs_align::{Place, arrange};
use crate::wikipedia_pairs_articles::{Floors, SectionRow, prose, section_rows};
use crate::wikipedia_pairs_hold_out::Exclusion;
use crate::wikipedia_pairs_leads::{LeadWriter, Leads};
use crate::wikipedia_pairs_link::{self, Likeness, Likenesses, Query};
use crate::wikipedia_pairs_rows::{Row, SHARD_ROWS, Set, Written, subject, write, write_all};
use crate::wikipedia_pairs_source::{DOCUMENT_COLUMNS, Page, Source, documents, keys_and_wikis, page_of};

#[derive(clap::Args)]
pub struct Arguments {
    /// The main files of USearchWiki: a folder or an `s3://` prefix.
    #[arg(long)]
    source: String,
    #[arg(long)]
    profile: Option<String>,
    /// The list that `hold-out` writes.
    #[arg(long)]
    exclude: PathBuf,
    #[arg(long)]
    out_root: PathBuf,
    /// A folder for the leads and links between the passes, removed at the end.
    #[arg(long)]
    scratch: PathBuf,
    /// Reads only the first files, each a sample of all languages.
    #[arg(long, default_value_t = usize::MAX)]
    files: usize,
    /// Rows of the aligned set, from the subjects most languages cover.
    #[arg(long, default_value_t = 10_000_000)]
    aligned_rows: usize,
    /// The least links of the same words to one article.
    #[arg(long, default_value_t = 2)]
    least_links: u32,
    /// The largest share of link words that repeat the article's title.
    #[arg(long, default_value_t = 0.1)]
    title_share: f64,
    #[arg(long, default_value_t = 256)]
    threads: usize,
}

/// What one article gives to the sets.
struct Found {
    key: u128,
    title: String,
    item: u32,
    is_held_out: bool,
    rows: Vec<SectionRow>,
}

#[derive(Default)]
struct Harvest {
    found: Vec<Found>,
    links: Vec<u8>,
    read: usize,
    excluded: usize,
}

struct Edition {
    name: String,
    floors: Floors,
    exclusion: Exclusion,
    rows: Vec<Row>,
    tests: Vec<Row>,
    seen: HashSet<u64>,
    leads: LeadWriter,
    links: BufWriter<File>,
    read: usize,
    excluded: usize,
    repeated: usize,
    sections: Written,
    held_out: Written,
}

/// The document's key with its section set, as USearchWiki names a section.
fn section_key(document: u128, section: u16) -> u128 {
    document | u128::from(section) << 22
}

/// The editions by the number that opens their documents' keys.
type Editions = Vec<Option<Edition>>;

impl Edition {
    fn take(&mut self, harvest: Harvest, train: &Set) -> Result<(), Failure> {
        self.read += harvest.read;
        self.excluded += harvest.excluded;
        self.links.write_all(&harvest.links)?;
        for Found { key, title, item, is_held_out, rows } in harvest.found {
            for row in rows {
                if !self.seen.insert(hash(&row.passage)) {
                    self.repeated += 1;
                    continue;
                }
                let is_lead = row.section == 0;
                if is_lead {
                    self.leads.push(key, item, is_held_out, &title, &row.passage)?;
                }
                let row = Row {
                    query: row.query,
                    passage: row.passage,
                    others: row.other_sections,
                    item: if is_lead { subject(key, item) } else { section_key(key, row.section) },
                    source: subject(key, item),
                    document: key,
                    detail: u32::from(row.section),
                };
                if is_held_out { self.tests.push(row) } else { self.rows.push(row) }
            }
            if self.rows.len() >= SHARD_ROWS {
                self.write_shard(train)?;
            }
        }
        Ok(())
    }

    /// Shuffles the rows at hand, which keeps the sections of one article apart, and writes them.
    fn write_shard(&mut self, set: &Set) -> Result<(), Failure> {
        let mut rows = std::mem::take(&mut self.rows);
        rows.sort_by_cached_key(|row| hash(row.item.to_be_bytes()));
        self.sections += write(set, &self.name, self.sections.shards, &rows.iter().collect::<Vec<_>>())?;
        Ok(())
    }
}

/// One row group's articles by edition.
fn harvest(source: &Source, editions: &Editions, stem: usize, group: usize) -> Result<HashMap<u16, Harvest>, Failure> {
    let batch = source.read(stem, group, &DOCUMENT_COLUMNS)?;
    let mut harvests: HashMap<u16, Harvest> = HashMap::new();
    for document in documents(&batch) {
        let Page { wiki, page } = page_of(document.key);
        let edition = editions[wiki as usize].as_ref().expect("an edition the first pass named");
        let harvest = harvests.entry(wiki).or_default();
        harvest.read += 1;
        if edition.exclusion.is_tested(page, document.title) {
            harvest.excluded += 1;
            continue;
        }
        let proses: Vec<_> = document.sections.iter().map(|&section| prose(section, edition.floors)).collect();
        if proses.iter().flatten().map(String::len).sum::<usize>() < edition.floors.article {
            continue;
        }
        let is_held_out = edition.exclusion.is_held_out(page);
        if !is_held_out {
            wikipedia_pairs_link::spill(&document, &proses, &mut harvest.links);
        }
        let rows = section_rows(document.title, &document.sections, &proses, document.key as u64 ^ u64::from(page));
        harvest.found.push(Found {
            key: document.key,
            title: document.title.into(),
            item: document.item,
            is_held_out,
            rows,
        });
    }
    Ok(harvests)
}

/// Counts the documents of every edition, and opens its scratch files.
fn open_editions(source: &Source, arguments: &Arguments) -> Result<Editions, Failure> {
    let count = |&(stem, group, _): &(usize, usize, u64)| {
        let (keys, names) = keys_and_wikis(&source.read(stem, group, &["key", "collection"])?);
        let mut counts: BTreeMap<u16, (usize, String)> =
            names.into_iter().map(|(wiki, name)| (wiki, (0, name))).collect();
        keys.iter().for_each(|&key| counts.get_mut(&page_of(key).wiki).expect("a named wiki").0 += 1);
        Ok(counts)
    };
    let mut counts: BTreeMap<u16, (usize, String)> = BTreeMap::new();
    for part in source.groups().par_iter().map(count).collect::<Result<Vec<_>, Failure>>()? {
        for (wiki, (count, name)) in part {
            counts.entry(wiki).or_insert((0, name)).0 += count;
        }
    }
    let mut exclusions = Exclusion::load(&arguments.exclude)?;
    let mut editions = Editions::new();
    for (wiki, (count, name)) in counts {
        editions.resize_with(wiki as usize + 1, || None);
        editions[wiki as usize] = Some(Edition {
            floors: Floors::for_edition(count),
            exclusion: exclusions.remove(&name).unwrap_or_default(),
            rows: Vec::new(),
            tests: Vec::new(),
            seen: HashSet::new(),
            leads: LeadWriter::new(&arguments.scratch.join(format!("{name}.leads")))?,
            links: BufWriter::new(File::create(arguments.scratch.join(format!("{name}.links")))?),
            read: 0,
            excluded: 0,
            repeated: 0,
            sections: Written::default(),
            held_out: Written::default(),
            name,
        });
    }
    if let Some(unknown) = exclusions.keys().next() {
        return Err(format!("the exclusion names {unknown}, which is no edition").into());
    }
    Ok(editions)
}

fn used(folder: &Path) -> u64 {
    std::fs::read_dir(folder)
        .map_or(0, |entries| entries.flatten().filter_map(|entry| entry.metadata().ok()).map(|file| file.len()).sum())
}

pub fn run(arguments: Arguments) -> Result<(), Failure> {
    rayon::ThreadPoolBuilder::new().num_threads(arguments.threads).build_global()?;
    let start = Instant::now();
    let set = |name: &str, split: &str, others, detail| Set {
        folder: arguments.out_root.join(name).join("v1").join(split),
        others,
        detail,
    };
    let sections = |split| set("wikipedia-sections", split, Some("other_sections"), "section");
    let anchors = |split| set("wikipedia-anchors", split, Some("other_leads"), "links");
    std::fs::create_dir_all(&arguments.scratch)?;
    let source = Source::open(&arguments.source, arguments.profile.as_deref())?;
    let mut editions = open_editions(&source, &arguments)?;
    eprintln!("{} documents of {} editions, {:?}", source.rows(), editions.iter().flatten().count(), start.elapsed());

    let groups: Vec<_> = source.groups().into_iter().filter(|group| group.0 < arguments.files).collect();
    let batches: Vec<_> = groups.chunks(2 * arguments.threads).collect();
    for (at, batch) in batches.iter().enumerate() {
        let harvests = batch.par_iter().map(|&(stem, group, _)| harvest(&source, &editions, stem, group));
        let mut by_edition: Vec<Vec<Harvest>> = Vec::new();
        by_edition.resize_with(editions.len(), Vec::new);
        for part in harvests.collect::<Result<Vec<_>, _>>()? {
            part.into_iter().for_each(|(wiki, harvest)| by_edition[wiki as usize].push(harvest));
        }
        editions.par_iter_mut().zip(by_edition).try_for_each(|(edition, harvests)| {
            let Some(edition) = edition else { return Ok(()) };
            harvests.into_iter().try_for_each(|harvest| edition.take(harvest, &sections("train")))
        })?;
        if at % 8 == 0 || at + 1 == batches.len() {
            let rows: usize = editions.iter().flatten().map(|edition| edition.sections.rows + edition.rows.len()).sum();
            eprintln!(
                "{} of {} batches, {rows} section rows, {} GB of scratch, {:?}",
                at + 1,
                batches.len(),
                used(&arguments.scratch) >> 30,
                start.elapsed()
            );
        }
    }
    editions.par_iter_mut().flatten().try_for_each(|edition| {
        edition.seen = HashSet::new();
        if !edition.rows.is_empty() {
            edition.write_shard(&sections("train"))?;
        }
        if !edition.tests.is_empty() {
            let tests: Vec<_> = edition.tests.iter().collect();
            edition.held_out = write(&sections("test"), &edition.name, 0, &tests)?;
        }
        edition.tests = Vec::new();
        edition.links.flush().map_err(Failure::from)
    })?;
    eprintln!("sections written, {:?}", start.elapsed());

    let mut tallies = Vec::new();
    let mut names = Vec::new();
    let mut leads: Vec<Option<Leads>> = Vec::new();
    for edition in editions {
        let Some(Edition { name, read, excluded, repeated, sections, held_out, leads: writer, .. }) = edition else {
            names.push(String::new());
            leads.push(None);
            tallies.push(None);
            continue;
        };
        names.push(name);
        leads.push(Some(writer.finish()?));
        tallies.push(Some((read, excluded, repeated, sections, held_out)));
    }
    let places = arrange(&leads, arguments.aligned_rows);
    let mut wanted: Vec<HashSet<u32>> = vec![HashSet::new(); leads.len()];
    places.iter().for_each(|&(wiki, at)| _ = wanted[wiki as usize].insert(at));

    println!(
        "language\tdocuments\texcluded\trepeated\tsection_rows\twith_other_sections\tsection_bytes\tleads\tanchor_rows\twith_other_leads\tanchor_bytes\taligned_rows\ttest_rows\ttest_anchor_rows"
    );
    // A link's words name their article in the edition's own language, and stand for a title in the
    // aligned set.
    let mut named: Vec<HashMap<u32, Box<str>>> = Vec::new();
    let (mut likenesses, mut totals) = (Likenesses::default(), [Written::default(); 4]);
    for ((name, leads), tally) in names.iter().zip(&leads).zip(tallies) {
        let (Some(leads), Some((read, excluded, repeated, section, held_out))) = (leads, tally) else {
            named.push(HashMap::new());
            continue;
        };
        let links = arguments.scratch.join(format!("{name}.links"));
        let (queries, likeness) =
            wikipedia_pairs_link::queries(&links, leads, arguments.least_links, arguments.title_share)?;
        std::fs::remove_file(links)?;
        for (all, own) in [(&mut likenesses.links, likeness.links), (&mut likenesses.queries, likeness.queries)] {
            all.iter_mut().zip(own).for_each(|(all, own)| *all += own);
        }
        let (tests, queries): (Vec<_>, Vec<_>) =
            queries.into_iter().partition(|query| leads.by_page[query.target as usize].is_held_out);
        let row = |query: &Query| {
            let lead = leads.by_page[query.target as usize];
            Row {
                query: query.words.to_string(),
                passage: leads.texts(query.target).1.into(),
                others: query.others.iter().map(|&at| leads.texts(at).1.into()).collect(),
                item: subject(lead.key, lead.item),
                source: subject(lead.key, lead.item),
                document: lead.key,
                detail: query.links,
            }
        };
        let anchor = write_all(&anchors("train"), name, &queries, row)?;
        let test_anchor = write_all(&anchors("test"), name, &tests, row)?;
        let wanted = &wanted[named.len()];
        let words =
            queries.into_iter().filter(|query| query.likeness != Likeness::Same && wanted.contains(&query.target));
        named.push(words.map(|query| (query.target, query.words)).collect());
        println!(
            "{name}\t{read}\t{excluded}\t{repeated}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}",
            section.rows,
            section.others,
            section.bytes,
            leads.by_page.len(),
            anchor.rows,
            anchor.others,
            anchor.bytes,
            wanted.len(),
            held_out.rows,
            test_anchor.rows
        );
        for (total, own) in totals.iter_mut().zip([section, anchor, held_out, test_anchor]) {
            *total += own;
        }
    }
    eprintln!("anchors written, {:?}", start.elapsed());
    eprintln!(
        "links by likeness to the title, same, part, other: {:?}; distinct words: {:?}",
        likenesses.links, likenesses.queries
    );

    let row = |&(wiki, at): &Place| {
        let leads = leads[wiki as usize].as_ref().expect("an edition with leads");
        let (title, text) = leads.texts(at);
        let lead = leads.by_page[at as usize];
        // Half the subjects that links name keep their title.
        let words = named[wiki as usize].get(&at).filter(|_| hash(lead.key.to_le_bytes()).is_multiple_of(2));
        Row {
            query: words.map_or(title, |words| words).into(),
            passage: text.into(),
            others: Vec::new(),
            item: subject(lead.key, lead.item),
            source: subject(lead.key, lead.item),
            document: lead.key,
            detail: u32::from(words.is_some()),
        }
    };
    let aligned = write_all(&set("wikipedia-aligned", "train", None, "is_link"), "mixed", &places, row)?;
    drop(leads);
    std::fs::remove_dir_all(&arguments.scratch)?;
    for (name, written) in
        ["sections", "anchors", "sections test", "anchors test"].iter().zip(totals).chain([(&"aligned", aligned)])
    {
        eprintln!(
            "{name}: {} rows, {} with negatives, {} shards, {} bytes on disk",
            written.rows, written.others, written.shards, written.bytes
        );
    }
    eprintln!("done, {:?}", start.elapsed());
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_section_is_named_beside_its_subject() {
        let document = 0x004a000cdcde804dad3c4ac000000000;
        assert_eq!(section_key(document, 1), 0x004a000cdcde804dad3c4ac000400000);
        assert_eq!(subject(document, 0x124fa6), 0xffff00124fa680008000000000000000);
        assert_eq!(subject(document, 0), document);
    }
}
