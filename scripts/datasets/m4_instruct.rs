//! M4-Instruct: about 3 million instructions over pictures with their responses, about 234 GB.
//!
//! They cover answering questions, reasoning, referring and captioning over many tasks of vision,
//! and fill the lack of instructions over pictures beside the training on pictures with captions.
//! The hub's `lmms-lab/M4-Instruct-Data` holds the annotations as JSON and the pictures in
//! `.tar.gz`, `.tar` and `.zip` archives, which hold nearly all of the bytes.
//! `fetch_downloads_by_ranges hub` with `--patterns` takes the JSON and only some of the archives;
//! without it, the whole repository comes.
//!
//! File: scripts/datasets/m4_instruct.rs
//! Author: Ash Vardanian
//! Date: July 5, 2026

use crate::library::downloads_and_row_readers::{Dataset, Source};

pub const DATASET: Dataset = Dataset {
    name: "m4-instruct",
    sources: &[Source::Hub { repository: "lmms-lab/M4-Instruct-Data", revision: "main", patterns: &["*"] }],
    sets: &[],
};
