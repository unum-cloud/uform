//! FineWeb-2: web text in many languages other than English, for masked text training.
//!
//! The hub's `HuggingFaceFW/fineweb-2` holds each language in `data/<code>/train/*.parquet` with
//! the column `text`. The set holds 42 of them, a subset each. The languages are Armenian,
//! Georgian, Thai, Korean, Hebrew and Kazakh, those that UForm 3 spoke and those of MIRACL, XM3600
//! and FLORES' Lao, and then Bulgarian, Slovak and Lithuanian.
//!
//! The first six are held whole, and another language whole up to 2,000,000 documents:
//! `fetch_downloads_by_ranges hub` takes its folder with `--patterns`. A larger one is drawn over
//! all its files, so every crawl is in it: `fetch_downloads_by_ranges rows --rows 2000000` takes
//! row groups of them at random. The six are fetched into a folder of their own and packed with
//! `pack_downloads_into_shards pairs fineweb-2 --parts 6`, and the rest with `--limit 2000000`.
//!
//! File: scripts/datasets/fineweb_2.rs
//! Author: Ash Vardanian
//! Date: July 5, 2026

use crate::library::downloads_and_row_readers::{Dataset, Reader, Set, Source, offer_text_column};

pub const DATASET: Dataset = Dataset {
    name: "fineweb-2",
    sources: &[Source::Hub {
        repository: "HuggingFaceFW/fineweb-2",
        revision: "af9c13333eb981300149d5ca60a8e9d659b276b9",
        patterns: &["data/*/train/*.parquet"],
    }],
    sets: &[Set {
        name: "fineweb-2",
        folder: "fineweb-2",
        reader: Reader::Texts { subsets: SUBSETS, read: offer_text_column },
    }],
};

/// Each subset and the folder of its language in the download.
const SUBSETS: &[(&str, &str)] = &[
    ("hy", "data/hye_Armn/train"),
    ("ka", "data/kat_Geor/train"),
    ("th", "data/tha_Thai/train"),
    ("ko", "data/kor_Hang/train"),
    ("he", "data/heb_Hebr/train"),
    ("kk", "data/kaz_Cyrl/train"),
    ("ar", "data/arb_Arab/train"),
    ("zh", "data/cmn_Hani/train"),
    ("fr", "data/fra_Latn/train"),
    ("de", "data/deu_Latn/train"),
    ("hi", "data/hin_Deva/train"),
    ("id", "data/ind_Latn/train"),
    ("it", "data/ita_Latn/train"),
    ("ja", "data/jpn_Jpan/train"),
    ("fa", "data/fas_Arab/train"),
    ("pl", "data/pol_Latn/train"),
    ("pt", "data/por_Latn/train"),
    ("ru", "data/rus_Cyrl/train"),
    ("es", "data/spa_Latn/train"),
    ("tr", "data/tur_Latn/train"),
    ("uk", "data/ukr_Cyrl/train"),
    ("vi", "data/vie_Latn/train"),
    ("bn", "data/ben_Beng/train"),
    ("fi", "data/fin_Latn/train"),
    ("sw", "data/swh_Latn/train"),
    ("te", "data/tel_Telu/train"),
    ("yo", "data/yor_Latn/train"),
    ("cs", "data/ces_Latn/train"),
    ("da", "data/dan_Latn/train"),
    ("el", "data/ell_Grek/train"),
    ("fil", "data/fil_Latn/train"),
    ("hr", "data/hrv_Latn/train"),
    ("hu", "data/hun_Latn/train"),
    ("mi", "data/mri_Latn/train"),
    ("nl", "data/nld_Latn/train"),
    ("no", "data/nob_Latn/train"),
    ("ro", "data/ron_Latn/train"),
    ("sv", "data/swe_Latn/train"),
    ("lo", "data/lao_Laoo/train"),
    ("bg", "data/bul_Cyrl/train"),
    ("sk", "data/slk_Latn/train"),
    ("lt", "data/lit_Latn/train"),
];
