//! FUNSD, Form Understanding in Noisy Scanned Documents: 199 scanned forms, under 100 MB.
//!
//! Every form is annotated in full, with the text read from it and where on the page it stands. The
//! set is tiny but of very high quality, and adds text inside pictures to sets of pictures with
//! captions; it serves evaluation and probes more than training. Both of the hub's copies are taken
//! whole, `nielsr/funsd` and `nielsr/funsd-layoutlmv3`, and read as fetched.
//!
//! File: scripts/datasets/funsd.rs
//! Author: Ash Vardanian
//! Date: July 5, 2026

use crate::library::downloads_and_row_readers::{Dataset, Source};

pub const DATASET: Dataset = Dataset {
    name: "funsd",
    sources: &[
        Source::Hub { repository: "nielsr/funsd", revision: "main", patterns: &["*"] },
        Source::Hub { repository: "nielsr/funsd-layoutlmv3", revision: "main", patterns: &["*"] },
    ],
    sets: &[],
};
