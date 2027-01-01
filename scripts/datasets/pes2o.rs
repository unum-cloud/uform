//! peS2o: the full text of scientific papers, for masked text training.
//!
//! The hub's `allenai/peS2o` holds `data/v3/train-*-of-0136.zst`, whose lines are
//! `{"source": ..., "id": ..., "text": ...}`. The files 0000 to 0029 hold titles with abstracts,
//! from S2AG, and the others the full text of open papers, from S2ORC, which alone is taken. The
//! set holds all of S2ORC's papers, as `pack_downloads_into_shards pairs pes2o --parts 6` makes it.
//!
//! File: scripts/datasets/pes2o.rs
//! Author: Ash Vardanian
//! Date: January 1, 2027

use std::fs::File;
use std::io::BufReader;
use std::path::Path;

use anyhow::{Context, Result};
use forkunion as fu;

use crate::library::downloads_and_row_readers::{
    Dataset, Draw, JsonFields, Reader, Set, Source, for_each_block, glob_paths,
};
use crate::library::worker_pools_and_footprint::try_fold;

pub const DATASET: Dataset = Dataset {
    name: "pes2o",
    sources: &[Source::Hub {
        repository: "allenai/peS2o",
        revision: "636a503e44a3ca1b58e01fb61eab0825cd574de0",
        patterns: &["data/v3/train-00[3-9]?-of-0136.zst", "data/v3/train-01??-of-0136.zst"],
    }],
    sets: &[Set { name: "pes2o", folder: "pes2o", reader: Reader::Texts { subsets: &[("all", "data/v3")], read } }],
};

fn read(download: &Path, draws: &mut [Draw], pool: &mut fu::ThreadPool) -> Result<()> {
    let paths = glob_paths(download, "*.zst")?;
    try_fold(pool, paths.len(), draws, |draw, at| {
        let path = &paths[at];
        let lines = BufReader::with_capacity(1 << 20, zstd::Decoder::new(File::open(path)?)?);
        let mut papers = JsonFields::new(["text"]);
        let offered = for_each_block(lines, |block| {
            papers.read(block)?;
            draw.offer_texts(papers.rows().map(|[text]| text));
            Ok(())
        });
        offered.with_context(|| path.display().to_string())
    })
}
