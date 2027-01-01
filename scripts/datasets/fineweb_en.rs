//! FineWeb: English web text, for masked text training.
//!
//! The hub's `HuggingFaceFW/fineweb` and `HuggingFaceFW/fineweb-edu`, the documents of it that a
//! classifier scores as educational, each hold `sample/10BT/*.parquet` with the column `text`, a
//! random sample of 10 billion tokens. The set holds both samples whole, in the subsets `en` and
//! `edu`, as `pack_downloads_into_shards pairs fineweb --parts 3` makes it.
//!
//! File: scripts/datasets/fineweb_en.rs
//! Author: Ash Vardanian
//! Date: July 5, 2026

use crate::library::downloads_and_row_readers::{Dataset, Reader, Set, Source, offer_text_column};

pub const DATASET: Dataset = Dataset {
    name: "fineweb-en",
    sources: &[
        Source::Hub {
            repository: "HuggingFaceFW/fineweb",
            revision: "9bb295ddab0e05d785b879661af7260fed5140fc",
            patterns: &["sample/10BT/*.parquet"],
        },
        Source::Hub {
            repository: "HuggingFaceFW/fineweb-edu",
            revision: "87f09149ef4734204d70ed1d046ddc9ca3f2b8f9",
            patterns: &["sample/10BT/*.parquet"],
        },
    ],
    sets: &[Set {
        name: "fineweb",
        folder: "fineweb",
        reader: Reader::Texts { subsets: SUBSETS, read: offer_text_column },
    }],
};

/// Each sample by its folder, beside the folder of the other's repository.
const SUBSETS: &[(&str, &str)] = &[("en", "sample/10BT"), ("edu", "../HuggingFaceFW--fineweb-edu/sample/10BT")];
