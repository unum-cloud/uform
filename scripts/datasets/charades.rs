//! Charades: films of people at home doing what a script asks, cut into the clips of its actions.
//!
//! The Python builder packs the clips. This file reads what Action Genome labels in their frames:
//! the objects around the person, and where each is to them, and writes sentences of it for
//! `annotate_spatial_captions`. The labels are data only: a pickle that names a global, builds an
//! object or calls anything is refused before it is decoded.
//!
//! A clip's frames are the labelled frames whose time, at the clip's frame rate, falls within it.
//! An object's place is the whole set of its spatial relations to the person. In each frame, the
//! first pair of objects whose places share no relation, whose classes are not too alike, whose
//! exchanged places are common enough for each class, and whose exchange no frame of the clip
//! shows, gives the frame's sentence; a clip gets at most four.
//!
//! File: scripts/datasets/charades.rs
//! Author: Ash Vardanian
//! Date: December 28, 2026

use std::collections::HashMap;
use std::fs;
use std::ops::Range;
use std::path::Path;

use anyhow::{Context, Result, bail, ensure};
use serde_pickle::{DeOptions, HashableValue, Value};
use stringzilla as sz;

use crate::library::downloads_and_row_readers::Dataset;
use crate::library::row_keys_and_fingerprints::read_hex;
use crate::library::worker_pools_and_footprint::Footprint;

/// The Python builder fetches and packs the films, and Action Genome's labels are fetched by hand.
pub const DATASET: Dataset = Dataset { name: "charades", sources: &[], sets: &[] };

/// The SHA-256 of Action Genome's `object_bbox_and_relationship.pkl`, the labels these rules
/// were checked on.
const LABELS_SHA256: &str = "3a1792f2ad4d5d60547fcdc9f54262844b90a1ace9e7a4fa56d031d3d0cb7960";
/// The least share of a class's placed labels that a place needs before a sentence puts the class
/// there.
const LEAST_SHARE: f64 = 0.05;

const SENTENCES_PER_CLIP: usize = 4;

/// The relations of a place as the labels name them and as a sentence writes them, in the order a
/// sentence writes them; each is the bit of its position.
const RELATIONS: [(&str, &str); 5] = [
    ("beneath", "beneath"),
    ("above", "above"),
    ("behind", "behind"),
    ("in_front_of", "in front of"),
    ("on_the_side_of", "beside"),
];
/// Relations that no object has at once.
const OPPOSITES: [[&str; 2]; 2] = [["above", "beneath"], ["in_front_of", "behind"]];
/// The bit of "in", which no sentence writes.
const IN: u8 = 1 << RELATIONS.len();
/// Every set of the relations that a sentence writes, the empty one included.
const PLACES: usize = 1 << RELATIONS.len();

/// Classes that a sentence names otherwise than by "a" and the class.
const PHRASES: [(&str, &str); 9] = [
    ("closet/cabinet", "a closet or cabinet"),
    ("cup/glass/bottle", "a cup, glass or bottle"),
    ("paper/notebook", "a paper or notebook"),
    ("phone/camera", "a phone or camera"),
    ("sofa/couch", "a sofa"),
    ("clothes", "some clothes"),
    ("food", "some food"),
    ("groceries", "some groceries"),
    ("medicine", "some medicine"),
];
/// Classes never exchanged with one another, since a sentence and its twin would read alike.
const ALIKE_CLASSES: [&[&str]; 9] = [
    &["door", "doorway", "doorknob"],
    &["food", "sandwich", "groceries", "dish"],
    &["bag", "groceries", "box"],
    &["clothes", "towel", "blanket"],
    &["bed", "pillow", "blanket"],
    &["closet/cabinet", "shelf", "refrigerator"],
    &["picture", "mirror", "window"],
    &["chair", "sofa/couch", "bed"],
    &["book", "paper/notebook"],
];
const UNPLACED: [&str; 2] = ["floor", "light"];

/// A visible object of a labelled frame.
#[derive(Clone, Copy)]
struct Object {
    class: u8,
    /// Every spatial relation it is labelled with, `IN` included.
    relations: u8,
    /// Its place, or zero where it has none.
    place: u8,
    holds: bool,
}

/// A labelled frame, with its visible objects in the file's order.
struct Frame {
    number: u32,
    objects: Range<usize>,
}

/// How a sentence writes a class, and where it may put it.
struct Class {
    phrase: String,
    verb: &'static str,
    /// The classes it is never exchanged with, by bit.
    alike: u64,
    /// The places it may be put in, by bit.
    places: u32,
}

/// What the labels say of every video.
pub struct Labels {
    /// The frames of each video in `frames`, by number.
    videos: HashMap<String, Range<usize>>,
    frames: Vec<Frame>,
    objects: Vec<Object>,
    classes: Vec<Class>,
}

/// A clip as its sentences need it.
pub struct Clip<'a> {
    pub video: &'a str,
    pub start: f64,
    pub end: f64,
    pub frames_per_second: f64,
}

/// What a worker reuses from clip to clip.
#[derive(Default)]
pub struct CaptionScratch {
    placed: Vec<Object>,
    exchanged: Vec<(u8, u8)>,
    pub sentences: [String; SENTENCES_PER_CLIP],
    pub twins: [String; SENTENCES_PER_CLIP],
}

/// Refuses a pickle whose opcodes do more than build plain data: one that names a global, builds an
/// object, calls anything or reaches outside the stream.
fn ensure_plain_pickle(bytes: &[u8]) -> Result<()> {
    let mut at = 0usize;
    loop {
        let opcode = *bytes.get(at).context("the pickle has no end")?;
        let length = |width: usize| -> Result<usize> {
            let field = bytes.get(at + 1..at + 1 + width).context("the pickle ends inside an opcode")?;
            Ok(field.iter().rev().fold(0usize, |length, &byte| length << 8 | usize::from(byte)).saturating_add(width))
        };
        let argument = match opcode {
            b'.' => return Ok(()),
            // Marks, empty and filled containers, `None`, `True`, `False` and the memo.
            b'(' | b'0' | b'1' | b'2' | b'N' | b')' | b']' | b'}' | b'a' | b'd' | b'e' | b'l' | b's' | b't' | b'u' => 0,
            0x85..=0x89 | 0x8f..=0x91 | 0x94 => 0,
            // Small integers, memo places, the protocol, floats and frames.
            b'K' | b'h' | b'q' | 0x80 => 1,
            b'M' => 2,
            b'J' | b'j' | b'r' => 4,
            b'G' | 0x95 => 8,
            // Numbers, strings and memo places written as a line.
            b'F' | b'I' | b'L' | b'S' | b'V' | b'g' | b'p' => {
                1 + bytes[at + 1..].iter().position(|&byte| byte == b'\n').context("the pickle ends inside a line")?
            }
            // Strings, bytes and long integers after their length.
            b'C' | b'U' | 0x8a | 0x8c => length(1)?,
            b'B' | b'T' | b'X' | 0x8b => length(4)?,
            0x8d | 0x8e | 0x96 => length(8)?,
            _ => bail!("the pickle holds the opcode {opcode:#04x} at byte {at}, which names or calls code"),
        };
        at = at.saturating_add(1).saturating_add(argument);
    }
}

/// Decodes a pickle of plain data.
// Its depth and size are not bounded, since only a file of `LABELS_SHA256` reaches it
fn read_pickle(bytes: &[u8]) -> Result<Value> {
    ensure_plain_pickle(bytes)?;
    Ok(serde_pickle::value_from_slice(bytes, DeOptions::new())?)
}

fn bit_of(name: &str) -> Option<u8> {
    RELATIONS.iter().position(|(label, _)| *label == name).map(|at| 1 << at)
}

fn relation_bit(relation: &Value) -> Result<u8> {
    let Value::String(name) = relation else { bail!("a spatial relation is {relation:?}") };
    if name == "in" {
        return Ok(IN);
    }
    bit_of(name).with_context(|| format!("an unknown spatial relation {name:?}"))
}

/// The object's place: all its relations, unless one is "in", two contradict, or its class is
/// never placed.
fn place_of(class: &str, relations: u8) -> u8 {
    let has = |name: &&str| bit_of(name).is_some_and(|bit| relations & bit != 0);
    let is_contradicted = OPPOSITES.iter().any(|pair| pair.iter().all(has));
    if relations & IN != 0 || is_contradicted || UNPLACED.contains(&class) { 0 } else { relations }
}

/// The object, if it is visible, with its class interned into `names`.
fn read_object(object: Value, names: &mut Vec<String>) -> Result<Option<Object>> {
    let Value::Dict(fields) = object else { bail!("an object is no dict") };
    let (mut class, mut visible, mut spatial, mut contacting) = (None, None, None, None);
    for (field, value) in fields {
        let HashableValue::String(field) = field else { continue };
        match field.as_str() {
            "class" => class = Some(value),
            "visible" => visible = Some(value),
            "spatial_relationship" => spatial = Some(value),
            "contacting_relationship" => contacting = Some(value),
            _ => {}
        }
    }
    match visible {
        Some(Value::Bool(true)) => {}
        Some(Value::Bool(false)) => return Ok(None),
        other => bail!("an object is visible as {other:?}"),
    }
    let Some(Value::String(name)) = class else { bail!("a visible object has no class") };
    let relations = match spatial.context("a visible object has no spatial relations")? {
        Value::None => 0,
        Value::List(listed) => {
            listed.iter().try_fold(0, |relations, relation| relation_bit(relation).map(|bit| relations | bit))?
        }
        other => bail!("the spatial relations are {other:?}"),
    };
    let holds = match contacting.context("a visible object has no contacting relations")? {
        Value::None => false,
        Value::List(listed) => {
            listed.iter().any(|relation| matches!(relation, Value::String(name) if name == "holding"))
        }
        other => bail!("the contacting relations are {other:?}"),
    };
    let class = match names.iter().position(|known| *known == name) {
        Some(at) => at,
        None => {
            ensure!(names.len() < 64, "the labels name more than 64 classes");
            names.push(name);
            names.len() - 1
        }
    };
    let place = place_of(&names[class], relations);
    Ok(Some(Object { class: u8::try_from(class)?, relations, place, holds }))
}

/// Each class as a sentence writes it, with the places it may be put in by the share of its placed
/// labels there, in the whole file.
fn classes_of(names: &[String], objects: &[Object]) -> Vec<Class> {
    let mut counts = vec![[0u32; PLACES]; names.len()];
    for object in objects.iter().filter(|object| object.place != 0) {
        counts[usize::from(object.class)][usize::from(object.place)] += 1;
    }
    let alike_to = |name: &str| {
        let alike = ALIKE_CLASSES.iter().filter(|set| set.contains(&name)).flat_map(|set| set.iter());
        alike.filter_map(|other| names.iter().position(|known| known == other)).fold(0u64, |alike, at| alike | 1 << at)
    };
    let class_of = |(name, counts): (&String, &[u32; PLACES])| {
        let total = counts.iter().sum::<u32>().max(1) as f64;
        let shares = counts.iter().map(|&count| count as f64 / total);
        let places =
            shares.enumerate().filter(|&(_, share)| share >= LEAST_SHARE).fold(0, |places, (at, _)| places | 1 << at);
        let phrase = match PHRASES.iter().find(|(class, _)| class == name) {
            Some((_, phrase)) => phrase.to_string(),
            None => format!("{} {name}", if name.starts_with(['a', 'e', 'i', 'o', 'u']) { "an" } else { "a" }),
        };
        Class { phrase, verb: if name == "clothes" { "are" } else { "is" }, alike: alike_to(name), places }
    };
    names.iter().zip(&counts).map(class_of).collect()
}

/// Writes the place's relations after a space, joined by "and".
fn write_place(out: &mut String, place: u8) {
    let words = RELATIONS.iter().enumerate().filter(|&(at, _)| place & (1 << at) != 0);
    for (order, (_, (_, word))) in words.enumerate() {
        out.push_str(if order == 0 { " " } else { " and " });
        out.push_str(word);
    }
}

impl Labels {
    /// Reads the labels, refusing any file but the one checked.
    pub fn read(path: &Path, footprint: &mut Footprint) -> Result<Self> {
        let bytes = fs::read(path)?;
        footprint.read += bytes.len() as u64;
        let is_checked = sz::Sha256::hash(&bytes) == read_hex(LABELS_SHA256)?;
        ensure!(is_checked, "{} has not the SHA-256 {LABELS_SHA256}", path.display());
        Self::from_value(read_pickle(&bytes)?)
    }

    /// The labels from their dict of frames, named as `<video>.mp4/<frame>.png`.
    fn from_value(value: Value) -> Result<Self> {
        let Value::Dict(entries) = value else { bail!("the labels are no dict of frames") };
        let (mut names, mut videos) = (Vec::new(), HashMap::<String, usize>::new());
        let (mut keyed, mut objects) = (Vec::with_capacity(entries.len()), Vec::new());
        for (key, listed) in entries {
            let HashableValue::String(key) = key else { bail!("a frame is named by {key:?}") };
            let Some((video, frame)) = key.split_once('/').filter(|(_, frame)| !frame.contains('/')) else {
                bail!("{key:?} names no video and frame")
            };
            let video = video.split('.').next().unwrap_or_default();
            let number = frame.split('.').next().unwrap_or_default().parse::<u32>();
            let number = number.with_context(|| format!("{key:?} names no frame number"))?;
            let video = match videos.get(video) {
                Some(&at) => at,
                None => {
                    videos.insert(video.to_owned(), videos.len());
                    videos.len() - 1
                }
            };
            let Value::List(listed) = listed else { bail!("{key:?} holds no list of objects") };
            let first = objects.len();
            for object in listed {
                if let Some(object) = read_object(object, &mut names).with_context(|| format!("in {key:?}"))? {
                    objects.push(object);
                }
            }
            keyed.push((video, Frame { number, objects: first..objects.len() }));
        }
        keyed.sort_unstable_by_key(|(video, frame)| (*video, frame.number));
        let twice = keyed.windows(2).find(|pair| (pair[0].0, pair[0].1.number) == (pair[1].0, pair[1].1.number));
        ensure!(twice.is_none(), "the frame {} of a video is labelled twice", twice.map_or(0, |pair| pair[0].1.number));
        let (mut ranges, mut start) = (vec![0..0; videos.len()], 0);
        for frames in keyed.chunk_by(|one, other| one.0 == other.0) {
            ranges[frames[0].0] = start..start + frames.len();
            start += frames.len();
        }
        let classes = classes_of(&names, &objects);
        Ok(Self {
            videos: videos.into_iter().map(|(name, at)| (name, ranges[at].clone())).collect(),
            frames: keyed.into_iter().map(|(_, frame)| frame).collect(),
            objects,
            classes,
        })
    }

    /// Whether the frame labels the class with every relation of the place, objects without a place
    /// included.
    fn shows(&self, frame: &Frame, class: u8, place: u8) -> bool {
        let objects = self.objects[frame.objects.clone()].iter().filter(|object| object.class == class);
        objects.fold(0, |relations, object| relations | object.relations) & place == place
    }

    /// Writes a sentence of two objects in their places and an optional third, the first in the
    /// person's hands where they hold it.
    fn write(&self, out: &mut String, pair: [Object; 2], third: Option<Object>) {
        out.clear();
        let count = 2 + usize::from(third.is_some());
        for (order, object) in pair.into_iter().chain(third).enumerate() {
            out.push_str(match order {
                0 => "",
                1 if count == 2 => " and ",
                1 => ", ",
                _ => ", and ",
            });
            let class = &self.classes[usize::from(object.class)];
            if order == 0 && object.holds {
                out.push_str("The person holds ");
                out.push_str(&class.phrase);
                write_place(out, object.place);
                out.push_str(" them");
            } else {
                out.push_str(&class.phrase);
                out.push(' ');
                out.push_str(class.verb);
                write_place(out, object.place);
                out.push_str(if order == 0 { " the person" } else { " them" });
            }
        }
        if let Some(head) = out.get_mut(..1) {
            head.make_ascii_uppercase();
        }
        out.push('.');
    }

    /// Writes the clip's sentences and their twins into the scratch, and returns how many it wrote.
    pub fn caption(&self, clip: &Clip, scratch: &mut CaptionScratch) -> usize {
        let Some(frames) = self.videos.get(clip.video) else { return 0 };
        let frames = &self.frames[frames.clone()];
        let time = |frame: &Frame| (frame.number as f64 - 1.0) / clip.frames_per_second;
        let first = frames.partition_point(|frame| time(frame) < clip.start);
        let end = frames.partition_point(|frame| time(frame) < clip.end).max(first);
        let frames = &frames[first..end];
        let CaptionScratch { placed, exchanged, sentences, twins } = scratch;
        exchanged.clear();
        let mut count = 0;
        for frame in frames {
            let objects = &self.objects[frame.objects.clone()];
            placed.clear();
            // A held object leads, so that its sentence can say the person holds it.
            placed.extend(objects.iter().filter(|object| object.place != 0 && object.holds));
            placed.extend(objects.iter().filter(|object| object.place != 0 && !object.holds));
            'pairs: for (first_at, first) in placed.iter().enumerate() {
                for (second_at, second) in placed.iter().enumerate().skip(first_at + 1) {
                    let (one, other) =
                        (&self.classes[usize::from(first.class)], &self.classes[usize::from(second.class)]);
                    let is_exchanged = exchanged
                        .iter()
                        .any(|&pair| pair == (first.class, second.class) || pair == (second.class, first.class));
                    let may_exchange = !is_exchanged
                        && one.alike & (1 << second.class) == 0
                        && first.place & second.place == 0
                        && one.places & (1 << second.place) != 0
                        && other.places & (1 << first.place) != 0;
                    let is_shown = |frame: &Frame| {
                        self.shows(frame, first.class, second.place) && self.shows(frame, second.class, first.place)
                    };
                    if !may_exchange || frames.iter().any(is_shown) {
                        continue;
                    }
                    let third = placed.iter().enumerate().find(|&(at, object)| {
                        at != first_at && at != second_at && object.place != first.place && object.place != second.place
                    });
                    let third = third.map(|(_, object)| *object);
                    self.write(&mut sentences[count], [*first, *second], third);
                    let twin = [Object { place: second.place, ..*first }, Object { place: first.place, ..*second }];
                    self.write(&mut twins[count], twin, third);
                    exchanged.push((first.class, second.class));
                    count += 1;
                    break 'pairs;
                }
            }
            if count == SENTENCES_PER_CLIP {
                break;
            }
        }
        count
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    type Labelled<'a> = (&'a str, &'a [&'a str], &'a [&'a str]);

    /// Labels of visible objects by frame, each as its class, spatial and contacting relations.
    fn labels(frames: &[(&str, &[Labelled])]) -> Labels {
        let texts = |names: &[&str]| Value::List(names.iter().map(|&name| Value::String(name.into())).collect());
        let object = |&(class, spatial, contacting): &Labelled| {
            let fields = [
                ("class", Value::String(class.into())),
                ("visible", Value::Bool(true)),
                ("spatial_relationship", texts(spatial)),
                ("contacting_relationship", texts(contacting)),
            ];
            Value::Dict(fields.into_iter().map(|(name, value)| (HashableValue::String(name.into()), value)).collect())
        };
        let frames = frames.iter().map(|&(key, objects)| {
            (HashableValue::String(key.into()), Value::List(objects.iter().map(object).collect()))
        });
        Labels::from_value(Value::Dict(frames.collect())).unwrap()
    }

    /// The sentences and twins of the clip of the video `CLIP` until `end`, at a frame a second.
    fn caption(labels: &Labels, end: f64) -> Vec<(String, String)> {
        let mut scratch = CaptionScratch::default();
        let count = labels.caption(&Clip { video: "CLIP", start: 0.0, end, frames_per_second: 1.0 }, &mut scratch);
        (0..count).map(|at| (scratch.sentences[at].clone(), scratch.twins[at].clone())).collect()
    }

    fn sentence(sentence: &str, twin: &str) -> Vec<(String, String)> {
        vec![(sentence.into(), twin.into())]
    }

    #[test]
    fn refuses_a_pickle_that_calls_even_a_builtin() {
        let set = b"\x80\x02c__builtin__\nset\n]\x85R.";
        assert!(serde_pickle::value_from_slice(set, DeOptions::new()).is_ok());
        assert!(read_pickle(set).is_err());
        let plain = Value::List(vec![Value::String("holding".into()), Value::Bool(true), Value::None]);
        assert_eq!(read_pickle(&serde_pickle::value_to_vec(&plain, Default::default()).unwrap()).unwrap(), plain);
    }

    #[test]
    fn places_leave_out_in_contradictions_and_floors() {
        let labels = labels(&[
            (
                "CLIP.mp4/000001.png",
                &[
                    ("book", &["in_front_of"], &[]),
                    ("box", &["in", "behind"], &[]),
                    ("bag", &["above", "beneath"], &[]),
                    ("floor", &["behind"], &[]),
                    ("table", &["on_the_side_of", "behind"], &[]),
                ],
            ),
            (
                "SEEN.mp4/000001.png",
                &[
                    ("book", &["behind"], &[]),
                    ("box", &["in_front_of"], &[]),
                    ("bag", &["in_front_of"], &[]),
                    ("floor", &["in_front_of"], &[]),
                    ("table", &["in_front_of"], &[]),
                ],
            ),
            ("SEEN.mp4/000002.png", &[("book", &["above", "beneath"], &[])]),
            ("SEEN.mp4/000003.png", &[("book", &["on_the_side_of", "behind"], &[])]),
        ]);
        let expected = sentence(
            "A book is in front of the person and a table is behind and beside them.",
            "A book is behind and beside the person and a table is in front of them.",
        );
        for [one, other] in OPPOSITES.map(|pair| pair.map(|name| bit_of(name).unwrap())) {
            assert_eq!([one, other, one | other].map(|relations| place_of("book", relations)), [one, other, 0]);
        }
        assert_eq!(caption(&labels, 10.0), expected);
    }

    #[test]
    fn alike_classes_are_never_exchanged() {
        let labels = labels(&[
            (
                "CLIP.mp4/000001.png",
                &[
                    ("chair", &["in_front_of"], &[]),
                    ("sofa/couch", &["on_the_side_of"], &[]),
                    ("table", &["behind"], &[]),
                ],
            ),
            (
                "SEEN.mp4/000001.png",
                &[("chair", &["behind"], &[]), ("sofa/couch", &["in_front_of"], &[]), ("table", &["in_front_of"], &[])],
            ),
            ("SEEN.mp4/000002.png", &[("chair", &["on_the_side_of"], &[])]),
        ]);
        let expected = sentence(
            "A chair is in front of the person, a table is behind them, and a sofa is beside them.",
            "A chair is behind the person, a table is in front of them, and a sofa is beside them.",
        );
        assert_eq!(caption(&labels, 10.0), expected);
    }

    #[test]
    fn a_frame_of_the_clip_that_shows_the_twin_skips_the_pair() {
        let labels = labels(&[
            ("CLIP.mp4/000001.png", &[("book", &["in_front_of"], &[]), ("table", &["on_the_side_of"], &[])]),
            ("CLIP.mp4/000002.png", &[("book", &["on_the_side_of"], &[]), ("table", &["in_front_of", "in"], &[])]),
            ("SEEN.mp4/000001.png", &[("table", &["in_front_of"], &[])]),
        ]);
        // The second frame shows the twin through a table that has no place.
        assert_eq!(caption(&labels, 10.0), []);
        let expected = sentence(
            "A book is in front of the person and a table is beside them.",
            "A book is beside the person and a table is in front of them.",
        );
        assert_eq!(caption(&labels, 1.0), expected);
    }

    #[test]
    fn a_held_object_comes_first_and_keeps_its_verb_in_the_twin() {
        let labels = labels(&[
            (
                "CLIP.mp4/000001.png",
                &[
                    ("clothes", &["behind"], &[]),
                    ("cup/glass/bottle", &["in_front_of"], &["holding"]),
                    ("food", &["on_the_side_of"], &["touching"]),
                ],
            ),
            ("SEEN.mp4/000001.png", &[("cup/glass/bottle", &["behind"], &[]), ("clothes", &["in_front_of"], &[])]),
        ]);
        let expected = sentence(
            "The person holds a cup, glass or bottle in front of them, some clothes are behind them, and some food is beside them.",
            "The person holds a cup, glass or bottle behind them, some clothes are in front of them, and some food is beside them.",
        );
        assert_eq!(caption(&labels, 10.0), expected);
    }
}
