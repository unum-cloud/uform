//! VGGSound: 200 thousand clips of ten seconds from YouTube, with sound, about 338 GB.
//!
//! Each clip has its sound, its frames and the label of a class. It is licensed CC BY 4.0, bridges
//! sound and film in training across the two, and is much cleaner than AudioSet at a fraction of
//! its size. The hub's `Loie/VGGSound` holds it in archives. `--files N` takes the first files in
//! the order of their paths, and without it the whole repository comes.
//!
//! File: scripts/datasets/vggsound.rs
//! Author: Ash Vardanian
//! Date: July 5, 2026

use crate::library::downloads_and_row_readers::{Dataset, Source};

pub const DATASET: Dataset = Dataset {
    name: "vggsound",
    sources: &[Source::Hub { repository: "Loie/VGGSound", revision: "main", patterns: &["*"] }],
    sets: &[],
};
