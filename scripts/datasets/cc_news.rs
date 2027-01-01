//! CC-News: news articles that Common Crawl found from 2016 to 2021, in many languages.
//!
//! The hub's `CloverSearch/cc-news-mutlilingual` ships `<year>/<language>.jsonl.gz`, the larger
//! languages split as `<language>00.jsonl.gz`, whose lines hold `title`, `maintext`, `url` and
//! `date_publish`. The set pairs each title with its article, which masked text training reads too,
//! in a subset a language: every distinct pair, or 2,000,000 drawn at random over all years where a
//! language holds more. Left out are an article without a text of its own, one whose text is a dump
//! of a website's database query or filler such as lorem ipsum, and one whose text only repeats its
//! title beside a byline, a date or a menu.
//!
//! The languages drawn are those the download holds, so the source can be fetched and packed a few
//! languages at a time, each with all of its files.
//!
//! File: scripts/datasets/cc_news.rs
//! Author: Ash Vardanian
//! Date: January 1, 2027

use std::collections::HashSet;
use std::fs::{self, File};
use std::io::BufReader;
use std::path::Path;

use anyhow::{Context, Result, anyhow, ensure};
use forkunion as fu;
use stringzilla as sz;

use crate::library::downloads_and_row_readers::{
    Dataset, Draw, Folders, JsonFields, Reader, Set, Source, file_name, for_each_block, glob_paths, rank,
    write_drawn_shards,
};
use crate::library::parquet_and_tar_shards::train_folder;
use crate::library::worker_pools_and_footprint::try_fold;

pub const DATASET: Dataset = Dataset {
    name: "cc-news",
    sources: &[Source::Hub {
        repository: "CloverSearch/cc-news-mutlilingual",
        revision: "6d1499db0744be2296bdde0cceb4aaa3ba6d23f3",
        patterns: &["*.jsonl.gz"],
    }],
    sets: &[Set { name: "cc-news", folder: "cc-news", reader: Reader::Shards(write) }],
};

/// The most pairs drawn of a language, which holds all it has if that is fewer.
const MOST: usize = 2_000_000;
/// Compressed bytes of download that hold at least one usable article in every large language.
const ARTICLE_BYTES: u64 = 4096;
/// The fewest letters and digits beside its title that an article holds, more than a byline has.
const BESIDE_TITLE: usize = 100;
/// Marks of a line that counts as nothing beside a title: Dinamani's byline, and Daily Thanthi's
/// line that repeats the title with its translation.
const STUB_LINES: [&str; 2] = ["| Published on :", "+ \"||\" +"];
/// Marks a dump of a database query that a website printed in place of its article.
const DUMP: &str = "WP_Query Object";
/// Words of lorem ipsum and of the Latin that page templates fill with: two of them make filler.
const FILLER: [&str; 14] = [
    "orem ipsum",
    "dolor sit amet",
    "consectetur adipiscing",
    "ellentesque",
    "vulputate",
    "voluptat",
    "voluptas",
    "accusantium",
    "necessitatibus",
    "consequatur",
    "perspiciatis",
    "repellendus",
    "quibusdam",
    "exercitationem",
];

/// What one worker draws of one language, and what it tells apart on the way.
struct Language {
    draw: Draw,
    /// The rank of every pair offered, by which exact repeats are counted.
    seen: HashSet<u64>,
    textless: usize,
    dumps: usize,
    filler: usize,
    title_alone: usize,
}

/// What one worker reads the articles of a file into, and what it draws of each language.
struct Worker {
    articles: JsonFields<2>,
    languages: Vec<Language>,
}

/// The language of a file, as `en` of `2017/en03.jsonl.gz`.
fn language_of(path: &Path) -> Result<&str> {
    let name = file_name(path)?.strip_suffix(".jsonl.gz").context("not a .jsonl.gz")?;
    Ok(name.trim_end_matches(|letter: char| letter.is_ascii_digit()))
}

/// Whether the article is its title with little beside it.
fn repeats_title(title: &str, text: &str) -> bool {
    let lines = text.lines().filter(|line| !STUB_LINES.iter().any(|mark| sz::find(line, mark).is_some()));
    let beside = lines.flat_map(|line| line.split(title)).flat_map(str::chars);
    let beside = beside.filter(|letter| letter.is_alphanumeric()).take(BESIDE_TITLE);
    !title.is_empty() && text.contains(title) && beside.count() < BESIDE_TITLE
}

/// Whether the text is filler that stands where an article should.
fn is_filler(text: &str) -> bool {
    FILLER.iter().filter(|word| sz::find(text, word).is_some()).take(2).count() == 2
}

fn write(folders: &Folders, pool: &mut fu::ThreadPool) -> Result<(usize, usize)> {
    let files = glob_paths(folders.download, "*/*.jsonl.gz")?;
    let mut codes = files.iter().map(|path| language_of(path)).collect::<Result<Vec<_>>>()?;
    codes.sort_unstable();
    codes.dedup();
    // A large language draws from the lowest ranks alone, as many as its bytes show to hold enough,
    // so the workers never hold all its articles: the pairs drawn are those of a draw of all.
    let mut parts = vec![0; codes.len()];
    for path in &files {
        let code = codes.binary_search(&language_of(path)?).map_err(|_| anyhow!("no such language"))?;
        parts[code] += fs::metadata(path)?.len();
    }
    parts.iter_mut().for_each(|bytes| *bytes = (*bytes / ARTICLE_BYTES / MOST as u64).max(1));
    let language = |&parts: &u64| Language {
        draw: Draw::new(MOST, 0, parts),
        seen: HashSet::new(),
        textless: 0,
        dumps: 0,
        filler: 0,
        title_alone: 0,
    };
    let worker =
        || Worker { articles: JsonFields::new(["title", "maintext"]), languages: parts.iter().map(language).collect() };
    let mut workers: Vec<_> = (0..pool.threads_count()).map(|_| worker()).collect();
    try_fold(pool, files.len(), &mut workers, |worker, at| {
        let path = &files[at];
        let code = codes.binary_search(&language_of(path)?).map_err(|_| anyhow!("no such language"))?;
        let lines = BufReader::with_capacity(1 << 20, flate2::read::MultiGzDecoder::new(File::open(path)?));
        let Worker { articles, languages } = worker;
        let Language { draw, seen, textless, dumps, filler, title_alone } = &mut languages[code];
        let offered = for_each_block(lines, |block| {
            articles.read(block)?;
            let pairs = articles.rows().map(|[title, text]| (title.trim(), text.trim()));
            let pairs = pairs.filter(|(title, text)| {
                if text.is_empty() {
                    *textless += 1;
                    return false;
                }
                if sz::find(text, DUMP).is_some() {
                    *dumps += 1;
                    return false;
                }
                if is_filler(text) {
                    *filler += 1;
                    return false;
                }
                let is_alone = repeats_title(title, text);
                *title_alone += usize::from(is_alone);
                !is_alone
            });
            draw.offer(pairs.inspect(|(title, text)| _ = seen.insert(rank(&[title, text]))));
            Ok(())
        });
        offered.with_context(|| path.display().to_string())
    })?;

    let folder = train_folder(folders.output, "cc-news", "v4")?;
    let (mut read, mut written) = (0, 0);
    let mut workers: Vec<_> = workers.into_iter().map(|worker| worker.languages.into_iter()).collect();
    for (code, parts) in codes.into_iter().zip(parts) {
        let (mut draws, mut seen) = (Vec::new(), HashSet::new());
        let (mut textless, mut dumps, mut filler, mut title_alone) = (0, 0, 0, 0);
        for language in workers.iter_mut().filter_map(Iterator::next) {
            draws.push(language.draw);
            seen.extend(language.seen);
            textless += language.textless;
            dumps += language.dumps;
            filler += language.filler;
            title_alone += language.title_alone;
        }
        let offered: usize = draws.iter().map(|draw| draw.offered).sum();
        let refused: usize = draws.iter().map(|draw| draw.refused).sum();
        let repeats = offered - seen.len();
        let kept = Draw::finish(draws);
        ensure!(parts == 1 || kept.pairs.len() == MOST, "the lowest ranks of {code} hold too few articles");
        let articles = offered + textless + dumps + filler + title_alone;
        println!(
            "cc-news {code}: {articles} articles, {textless} have no text, {dumps} are database dumps, {filler} are \
             filler, {title_alone} only repeat the title, {refused} pairs are too short or hold one text twice, \
             {repeats} repeat another, {} drawn",
            kept.pairs.len(),
        );
        read += articles;
        write_drawn_shards(&folder, code, &["title", "text"], &kept, None, 0, pool)?;
        written += kept.pairs.len();
    }
    Ok((read, written))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_language_is_read_of_every_part_and_an_article_of_its_title_alone_is_told() {
        assert_eq!(language_of(Path::new("2017/en03.jsonl.gz")).unwrap(), "en");
        assert!(repeats_title("Rain in Yerevan", "Rain in Yerevan\n\nRain in Yerevan"));
        assert!(repeats_title("Rain in Yerevan", "Rain in Yerevan\nBy DIN | Published on : 5th May 2021 12:00 AM"));
        let article = format!("Rain in Yerevan\n{}", "The match was stopped. ".repeat(6));
        assert!(!repeats_title("Rain in Yerevan", &article));
        assert!(!repeats_title("Rain in Yerevan", "The match was stopped."));
        assert!(!repeats_title("", "The match was stopped."));
        let stub = format!("Rain in Yerevan\n+ \"||\" + {}", "Rain in Yerevan stopped the match. ".repeat(6));
        assert!(repeats_title("Rain in Yerevan", &stub));
        assert!(is_filler("Lorem ipsum dolor sit amet."));
        assert!(!is_filler("The printer asked for lorem ipsum."));
    }
}
