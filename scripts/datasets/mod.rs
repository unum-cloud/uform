//! A file for each dataset: what it is, where it lives, and how its rows are read.
//!
//! File: scripts/datasets/mod.rs
//! Author: Ash Vardanian
//! Date: December 28, 2026

pub mod aeslc;
pub mod arxiv_abstracts;
pub mod audiocaps;
pub mod audioset;
pub mod c4_200m;
pub mod cc12m;
pub mod cc_news;
pub mod charades;
pub mod code_contests;
pub mod code_search_net;
pub mod compile_ir;
pub mod datacomp_small;
pub mod fineweb_2;
pub mod fineweb_en;
pub mod finewiki;
pub mod fireviewer;
pub mod freesound;
pub mod funsd;
pub mod github_typo;
pub mod google_text_norm;
pub mod hackernews;
pub mod hmdb51;
pub mod inaturalist;
pub mod laion_aesthetics;
pub mod laion_cc3m;
pub mod m4_instruct;
pub mod mevid;
pub mod mrvs;
pub mod msmarco;
pub mod nexar;
pub mod openfoodfacts;
pub mod opensurfaces;
pub mod pe_video;
pub mod pes2o;
pub mod poj_104;
pub mod pop_memoire;
pub mod post_ocr;
pub mod rsicd;
pub mod s2orc;
pub mod seraphim_drones;
pub mod stackexchange;
pub mod stackoverflow;
pub mod starcoderdata;
pub mod the_vault;
pub mod vggsound;
pub mod webfaq;
pub mod webvid_10m;
pub mod wikipedia;
pub mod wit;
pub mod xd_violence;
pub mod xlcost;

use anyhow::{Context, Result};

use crate::library::downloads_and_row_readers::{Dataset, Set};

/// Every dataset, by its file.
pub const DATASETS: &[&Dataset] = &[
    &aeslc::DATASET,
    &arxiv_abstracts::DATASET,
    &audiocaps::DATASET,
    &audioset::DATASET,
    &c4_200m::DATASET,
    &cc12m::DATASET,
    &cc_news::DATASET,
    &charades::DATASET,
    &code_contests::DATASET,
    &code_search_net::DATASET,
    &compile_ir::DATASET,
    &datacomp_small::DATASET,
    &fineweb_2::DATASET,
    &fineweb_en::DATASET,
    &finewiki::DATASET,
    &fireviewer::DATASET,
    &freesound::DATASET,
    &funsd::DATASET,
    &github_typo::DATASET,
    &google_text_norm::DATASET,
    &hackernews::DATASET,
    &hmdb51::DATASET,
    &inaturalist::DATASET,
    &laion_aesthetics::DATASET,
    &laion_cc3m::DATASET,
    &m4_instruct::DATASET,
    &mevid::DATASET,
    &mrvs::DATASET,
    &msmarco::DATASET,
    &nexar::DATASET,
    &openfoodfacts::DATASET,
    &opensurfaces::DATASET,
    &pe_video::DATASET,
    &pes2o::DATASET,
    &poj_104::DATASET,
    &pop_memoire::DATASET,
    &post_ocr::DATASET,
    &rsicd::DATASET,
    &s2orc::DATASET,
    &seraphim_drones::DATASET,
    &stackexchange::DATASET,
    &stackoverflow::DATASET,
    &starcoderdata::DATASET,
    &the_vault::DATASET,
    &vggsound::DATASET,
    &webfaq::DATASET,
    &webvid_10m::DATASET,
    &wikipedia::DATASET,
    &wit::DATASET,
    &xd_violence::DATASET,
    &xlcost::DATASET,
];

/// The dataset of that name.
pub fn find_dataset(name: &str) -> Result<&'static Dataset> {
    let dataset = DATASETS.iter().find(|dataset| dataset.name == name);
    dataset.copied().with_context(|| format!("no file of `datasets/` names {name}"))
}

/// The set of that name, with the dataset it is made from.
pub fn find_set(name: &str) -> Result<(&'static Dataset, &'static Set)> {
    let sets = DATASETS.iter().flat_map(|dataset| dataset.sets.iter().map(move |set| (*dataset, set)));
    { sets }.find(|(_, set)| set.name == name).with_context(|| format!("no file of `datasets/` makes a set {name}"))
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;

    use super::*;

    #[test]
    fn every_dataset_file_is_listed_under_its_own_name() {
        let files = glob::glob(concat!(env!("CARGO_MANIFEST_DIR"), "/datasets/*.rs")).unwrap();
        let files = files.map(|path| path.unwrap().file_stem().unwrap().to_str().unwrap().to_string());
        let files = files.filter(|name| name != "mod");
        let listed = DATASETS.iter().map(|dataset| dataset.name.replace('-', "_"));
        assert_eq!(files.collect::<Vec<_>>(), listed.collect::<Vec<_>>());
    }

    #[test]
    fn no_two_sets_share_a_name() {
        let names: Vec<_> = DATASETS.iter().flat_map(|dataset| dataset.sets).map(|set| set.name).collect();
        assert_eq!(names.iter().collect::<BTreeSet<_>>().len(), names.len());
    }
}
