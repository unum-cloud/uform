//! C4_200M: 185 million pairs of a corrupted sentence and the correct one, for correcting grammar.
//!
//! They were made by corrupting the cleaned English crawl of C4, with code under the Apache
//! licence. The hub's `liweili/c4_200m` ships one `data.zip` of about 14.9 GB, which holds ten
//! files `C4_200M.tsv-NNNNN-of-00010` of about 4.9 GB each, 49 GB in all. They are read out of the
//! archive, never unpacked to disk, and all ten are read. Each line is the corrupted sentence, a
//! tab and the corrected one.
//!
//! The set teaches a model that small faults of the surface leave the meaning as it was.
//!
//! File: scripts/datasets/c4_200m.rs
//! Author: Ash Vardanian
//! Date: July 5, 2026

use std::fs::File;
use std::io::BufReader;
use std::path::Path;

use anyhow::Result;
use forkunion as fu;

use crate::library::downloads_and_row_readers::{Dataset, Draw, Reader, Set, Source, for_each_block};
use crate::library::worker_pools_and_footprint::try_fold;

pub const DATASET: Dataset = Dataset {
    name: "c4-200m",
    sources: &[Source::Hub { repository: "liweili/c4_200m", revision: "main", patterns: &["data.zip"] }],
    sets: &[Set {
        name: "c4-200m",
        folder: "c4-200m",
        reader: Reader::Pairs { columns: ["corrupted", "corrected"], read },
    }],
};

fn read(download: &Path, draws: &mut [Draw], pool: &mut fu::ThreadPool) -> Result<()> {
    let path = download.join("data.zip");
    let open = || -> Result<_> { Ok(zip::ZipArchive::new(BufReader::with_capacity(1 << 20, File::open(&path)?))?) };
    let count = open()?.len();
    try_fold(pool, count, draws, |draw, at| {
        let mut archive = open()?;
        let entry = archive.by_index(at)?;
        if !entry.name().contains(".tsv") || entry.name().contains("__MACOSX") {
            return Ok(());
        }
        for_each_block(BufReader::with_capacity(1 << 20, entry), |block| {
            draw.offer(block.lines().filter_map(|line| line.split_once('\t')));
            Ok(())
        })
    })
}
