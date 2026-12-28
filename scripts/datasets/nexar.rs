//! Nexar Collision Prediction: 1,500 dashcam videos of forty seconds, about 31 GB.
//!
//! The training set pairs 750 videos that end in a collision or near miss with 750 of uneventful
//! driving, each tagged with its light, weather and road scene. The hub's
//! `akhil0790/nexar_collision_prediction` ships `train/{positive,negative}/<N>.mp4` with a
//! `metadata.csv` per folder: `file_name`, `time_of_event`, `time_of_alert`, `light_conditions`,
//! `weather` and `scene`.
//!
//! Each video is cut at its keyframes into clips of about 10 s. A negative video is captioned
//! throughout as normal driving, a positive one only on the clips that overlap the span from its
//! first alert to the event, so that the uneventful lead-up and the aftermath are never
//! mislabelled: they go to the uncaptioned shards. Every clip is grounded by the folder's label
//! over the event span, and by its scene, weather and light.
//!
//! The test sets are held out of training and packed apart, as `nexar-heldout`. The layout of their
//! folders, `test-public` and `test-private`, is the one that the Python downloader before this
//! file read, and was not checked against a download.
//!
//! File: scripts/datasets/nexar.rs
//! Author: Ash Vardanian
//! Date: December 14, 2026

use std::fmt::Write as _;
use std::path::Path;

use anyhow::Result;

use crate::library::downloads_and_row_readers::{
    Dataset, FilmReader, Films, Reader, Role, Set, Source, csv_column, file_stem,
};

pub const DATASET: Dataset = Dataset {
    name: "nexar",
    sources: &[Source::Hub {
        repository: "akhil0790/nexar_collision_prediction",
        revision: "main",
        patterns: &["train/*", "test-public/*", "test-private/*"],
    }],
    sets: &[
        Set {
            name: "nexar",
            folder: "nexar",
            reader: Reader::Films(FilmReader {
                corpus: "Nexar",
                subsets: ["captioned", "uncaptioned"],
                list: list_training,
            }),
        },
        Set {
            name: "nexar-heldout",
            folder: "nexar-heldout",
            reader: Reader::Films(FilmReader {
                corpus: "Nexar",
                subsets: ["captioned", "uncaptioned"],
                list: list_held_out,
            }),
        },
    ],
};

/// The two folders of a split, and how each captions its event span.
const EVENTS: [(&str, &str); 2] =
    [("positive", "dashcam video of a collision or near miss"), ("negative", "dashcam video of normal driving")];

fn list_training(download: &Path, films: &mut Films) -> Result<()> {
    list_split(&download.join("train"), films)
}

fn list_held_out(download: &Path, films: &mut Films) -> Result<()> {
    list_split(&download.join("test-public"), films)?;
    list_split(&download.join("test-private"), films)
}

fn list_split(split: &Path, films: &mut Films) -> Result<()> {
    let mut text = String::new();
    for (label, event) in EVENTS {
        let videos = split.join(label);
        let mut reader = csv::Reader::from_path(videos.join("metadata.csv"))?;
        let headers = reader.headers()?;
        let names = ["file_name", "time_of_event", "time_of_alert", "light_conditions", "weather", "scene"];
        let [file, event_time, alert_time, light, weather, scene] = names.map(|name| csv_column(headers, name));
        let [file, event_time, alert_time, light, weather, scene] =
            [file?, event_time?, alert_time?, light?, weather?, scene?];
        let mut path = videos.clone();
        for record in reader.records() {
            let record = record?;
            path.clone_from(&videos);
            path.push(&record[file]);
            if !path.exists() {
                continue;
            }
            let seconds = match &record[event_time] {
                "" => 0.0..f64::INFINITY,
                event_time => record[alert_time].parse::<f64>()?..event_time.parse::<f64>()?,
            };
            films.file(&path, file_stem(&path)?, label)?;
            films.span(Role::Caption, seconds.clone(), event);
            text.clear();
            write!(text, "{} road, {} weather, {} light", &record[scene], &record[weather], &record[light])?;
            text.make_ascii_lowercase();
            films.span(Role::Caption, seconds.clone(), &text);
            films.span(Role::Grounding, seconds, label);
            for (reading, unit) in [(&record[scene], "road"), (&record[weather], "weather"), (&record[light], "light")]
            {
                text.clear();
                write!(text, "{reading} {unit}")?;
                text.make_ascii_lowercase();
                films.whole(Role::Grounding, &text);
            }
        }
    }
    Ok(())
}
