//! MRVS: 20 long videos of public safety with 170 timed events, about 39 GB.
//!
//! MRVS, of CHI 2026, films staged and real incidents from robots on the ground, such as snatched
//! bags, falls, fights and theft from cars, and marks the span of each event in long recordings.
//! The hub's `Puqi7/MRVS_anomaly_long_video_dataset` ships the recordings at 1080p at its root, and
//! `event_annotations.csv` with `Event`, `Video File`, `Start Time` and `End Time` as `MM:SS`.
//!
//! Each recording is cut at its keyframes into clips of about 10 s, captioned with the events whose
//! spans overlap them. An event without a span is left out, as is a recording that no event names.
//! The release has no split.
//!
//! File: scripts/datasets/mrvs.rs
//! Author: Ash Vardanian
//! Date: December 14, 2026

use std::path::Path;

use anyhow::Result;

use crate::library::downloads_and_row_readers::{
    Dataset, FilmReader, Films, Reader, Role, Set, Source, csv_column, file_stem, glob_paths,
};

pub const DATASET: Dataset = Dataset {
    name: "mrvs",
    sources: &[Source::Hub { repository: "Puqi7/MRVS_anomaly_long_video_dataset", revision: "main", patterns: &["*"] }],
    sets: &[Set {
        name: "mrvs",
        folder: "mrvs",
        reader: Reader::Films(FilmReader { corpus: "MRVS", subsets: ["captioned", "uncaptioned"], list }),
    }],
};

/// Seconds from an `[HH:]MM:SS` clock reading.
fn clock_seconds(clock: &str) -> Result<f64> {
    clock.split(':').try_fold(0.0, |total, field| Ok(total * 60.0 + field.trim().parse::<f64>()?))
}

fn list(folder: &Path, films: &mut Films) -> Result<()> {
    let annotations = glob_paths(folder, "**/event_annotations.csv")?.swap_remove(0);
    let mut reader = csv::Reader::from_path(&annotations)?;
    let headers = reader.headers()?;
    let [event, file, start, end] =
        ["Event", "Video File", "Start Time", "End Time"].map(|name| csv_column(headers, name));
    let [event, file, start, end] = [event?, file?, start?, end?];
    let mut texts = String::new();
    let mut add = |text: &str| {
        let at = texts.len();
        texts.push_str(text);
        at..texts.len()
    };
    let mut events = Vec::new();
    for record in reader.records() {
        let record = record?;
        if !record[start].is_empty() && !record[end].is_empty() && !record[event].is_empty() {
            let seconds = clock_seconds(&record[start])?..clock_seconds(&record[end])?;
            events.push((add(record[file].trim()), seconds, add(record[event].trim())));
        }
    }
    events.sort_by(|(left, ..), (right, ..)| texts[left.clone()].cmp(&texts[right.clone()]));
    for group in events.chunk_by(|(left, ..), (right, ..)| texts[left.clone()] == texts[right.clone()]) {
        let path = folder.join(&texts[group[0].0.clone()]);
        if !path.exists() {
            continue;
        }
        films.file(&path, file_stem(&path)?, "")?;
        for (_, seconds, text) in group {
            films.span(Role::Caption, seconds.clone(), &texts[text.clone()]);
        }
    }
    Ok(())
}
