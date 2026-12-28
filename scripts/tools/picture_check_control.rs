//! Altered copies of training pictures, to see which of them the check finds again.
//!
//! File: scripts/tools/picture_check_control.rs
//! Author: Ash Vardanian
//! Date: December 27, 2026

use anyhow::Result;
use rayon::prelude::*;
use turbojpeg::{Compressor, Decompressor, Image, PixelFormat, Subsamp};

use crate::Shard;
use crate::picture_check_hash::{Picture, decode};

/// A name, the longer side after resizing or zero to keep it, the share cut from each edge (left,
/// top, right, bottom), and the quality of the new encoding. A negative cut adds a black border,
/// and NaN keeps the square in the middle.
type Alteration = (&'static str, usize, [f64; 4], i32);

const ALTERATIONS: [Alteration; 12] = [
    ("quality-50", 0, [0.0; 4], 50),
    ("quality-20", 0, [0.0; 4], 20),
    ("side-512", 512, [0.0; 4], 85),
    ("side-256", 256, [0.0; 4], 75),
    ("side-128", 128, [0.0; 4], 75),
    ("crop-2%-each-side", 512, [0.02; 4], 80),
    ("crop-5%-each-side", 512, [0.05; 4], 80),
    ("crop-10%-each-side", 512, [0.1; 4], 80),
    ("crop-10%-one-side", 512, [0.1, 0.0, 0.0, 0.0], 80),
    ("crop-15%-each-side", 512, [0.15; 4], 80),
    ("square", 256, [f64::NAN; 4], 80),
    ("border-5%", 512, [-0.05; 4], 80),
];

fn alter(jpeg: &[u8], (_, side, cuts, quality): Alteration) -> Result<Vec<u8>> {
    let source = turbojpeg::decompress(jpeg, PixelFormat::RGB)?;
    let (width, height) = (source.width as f64, source.height as f64);
    let cuts = if cuts[0].is_nan() {
        [width, height, width, height].map(|side| (1.0 - width.min(height) / side) / 2.0)
    } else {
        cuts
    };
    let (left, top) = (cuts[0] * width, cuts[1] * height);
    let (kept_width, kept_height) = (width * (1.0 - cuts[0] - cuts[2]), height * (1.0 - cuts[1] - cuts[3]));
    let scale = if side == 0 { 1.0 } else { (side as f64 / kept_width.max(kept_height)).min(1.0) };
    let (new_width, new_height) =
        (((kept_width * scale).round() as usize).max(1), ((kept_height * scale).round() as usize).max(1));
    let mut pixels = vec![0u8; new_width * new_height * 3];
    for (at, pixel) in pixels.chunks_mut(3).enumerate() {
        // The mean of the source pixels under the new one.
        let span = |at: usize, start: f64, step: f64, end: usize| {
            let first = (start + at as f64 * step).round();
            let last = (start + (at + 1) as f64 * step).round().max(first + 1.0);
            first.max(0.0) as usize..(last.max(0.0) as usize).min(end)
        };
        let columns = span(at % new_width, left, kept_width / new_width as f64, source.width);
        let rows = span(at / new_width, top, kept_height / new_height as f64, source.height);
        let count = (columns.len() * rows.len()).max(1);
        for (channel, value) in pixel.iter_mut().enumerate() {
            let places = rows.clone().flat_map(|row| columns.clone().map(move |column| (row, column)));
            let sum: usize =
                places.map(|(row, column)| source.pixels[row * source.pitch + column * 3 + channel] as usize).sum();
            *value = (sum / count) as u8;
        }
    }
    let mut compressor = Compressor::new()?;
    compressor.set_quality(quality)?;
    compressor.set_subsamp(Subsamp::Sub2x2)?;
    let image = Image {
        pixels: pixels.as_slice(),
        width: new_width,
        pitch: new_width * 3,
        height: new_height,
        format: PixelFormat::RGB,
    };
    Ok(compressor.compress_to_vec(image)?)
}

/// Every alteration of `count` pictures spread over the shards, labelled by the alteration and the
/// picture's place.
pub fn altered_copies(shards: &[Shard], count: usize) -> Result<Vec<(String, String, Picture)>> {
    let places: Vec<(usize, usize)> =
        (0..shards.len()).flat_map(|shard| (0..shards[shard].ranges.len()).map(move |row| (shard, row))).collect();
    let chosen = places.par_iter().step_by(places.len().div_ceil(count));
    let copies = chosen.map(|&(shard, row)| {
        let jpeg = shards[shard].read(row)?;
        let place = format!("{} row {row}", shards[shard].path.file_stem().unwrap().display());
        ALTERATIONS
            .into_iter()
            .map(|alteration| {
                let picture = decode(&alter(&jpeg, alteration)?, &mut Decompressor::new()?)?;
                Ok((format!("{} item", alteration.0), place.clone(), picture))
            })
            .collect::<Result<Vec<_>>>()
    });
    Ok(copies.collect::<Result<Vec<_>>>()?.into_iter().flatten().collect())
}
