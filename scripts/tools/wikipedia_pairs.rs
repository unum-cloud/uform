//! Retrieval pairs from the articles of USearchWiki.
//!
//! File: scripts/tools/wikipedia_pairs.rs
//! Author: Ash Vardanian
//! Date: December 27, 2026

mod wikipedia_pairs_align;
mod wikipedia_pairs_articles;
mod wikipedia_pairs_export;
mod wikipedia_pairs_hold_out;
mod wikipedia_pairs_leads;
mod wikipedia_pairs_link;
mod wikipedia_pairs_rows;
mod wikipedia_pairs_source;

use clap::{Parser, Subcommand};
use corpus_tools::shards;

/// Retrieval pairs from the articles of USearchWiki.
#[derive(Parser)]
struct Arguments {
    #[command(subcommand)]
    verb: Verb,
}

#[derive(Subcommand)]
enum Verb {
    /// Lists the articles that never train: the last of the shuffle beside those that hold test
    /// passages.
    HoldOut(wikipedia_pairs_hold_out::Arguments),
    /// Writes sections, links and aligned leads as Parquet shards, one language each where a row
    /// has one.
    Export(wikipedia_pairs_export::Arguments),
}

pub type Failure = Box<dyn std::error::Error + Send + Sync>;

fn main() -> Result<(), Failure> {
    match Arguments::parse().verb {
        Verb::HoldOut(arguments) => wikipedia_pairs_hold_out::run(arguments),
        Verb::Export(arguments) => wikipedia_pairs_export::run(arguments),
    }?;
    eprintln!("peak memory {}", shards::peak_memory()?);
    Ok(())
}
