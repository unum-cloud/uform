//! What of a picture is compared: whether each cell of a grid is brighter than the next one, for
//! the whole frame and for the frame without some of its edges.
//!
//! File: scripts/tools/picture_check_hash.rs
//! Author: Ash Vardanian
//! Date: December 27, 2026

use anyhow::{Result, ensure};
use turbojpeg::{Decompressor, Image, PixelFormat, ScalingFactor};

const COARSE: usize = 8;
const FINE: usize = 16;
/// Across and down.
const FINE_BITS: usize = 2 * FINE * FINE;
/// The shares of a side that a window leaves out.
const EDGES: [f64; 2] = [0.04, 0.08];
/// The whole frame, every choice of the four edges to leave out at both shares, and the square in
/// the middle.
pub const WINDOWS: usize = 32;
/// A picture is decoded at an eighth, a quarter or half of its size while its shorter side keeps
/// this many pixels.
const SHORTEST_SIDE: usize = 64;

pub type Coarse = [u64; 2];

/// One window of a picture.
#[derive(Clone)]
pub struct Hash {
    fine: [u64; FINE_BITS / 64],
    /// The brightness of each cell.
    cells: [f32; FINE * FINE],
    /// The brightness less the mean of the cell's row and of its column: what is left of a picture
    /// that is more than an even sky over an even ground, or a frame around an even field.
    details: [f32; FINE * FINE],
}

pub struct Picture {
    /// Every window's, the whole frame first.
    pub coarse: [Coarse; WINDOWS],
    sums: Sums,
}

/// Sums of the brightness above and left of every pixel corner.
struct Sums {
    width: usize,
    height: usize,
    sums: Vec<u32>,
}

impl Sums {
    fn new(pixels: &[u8], width: usize, height: usize) -> Self {
        let mut sums = vec![0u32; (width + 1) * (height + 1)];
        for row in 0..height {
            let mut line = 0;
            for column in 0..width {
                line += pixels[row * width + column] as u32;
                sums[(row + 1) * (width + 1) + column + 1] = sums[row * (width + 1) + column + 1] + line;
            }
        }
        Self { width, height, sums }
    }

    /// The sum above and left of a point between pixel corners.
    fn at(&self, x: f64, y: f64) -> f64 {
        let (column, row) = ((x as usize).min(self.width - 1), (y as usize).min(self.height - 1));
        let (right, down) = (x - column as f64, y - row as f64);
        let corner = |row: usize, column: usize| self.sums[row * (self.width + 1) + column] as f64;
        (corner(row, column) * (1.0 - right) + corner(row, column + 1) * right) * (1.0 - down)
            + (corner(row + 1, column) * (1.0 - right) + corner(row + 1, column + 1) * right) * down
    }

    /// The left, top, right and bottom that a window leaves out.
    fn edges(&self, window: usize) -> [f64; 4] {
        let sides = [self.width as f64, self.height as f64];
        if window == WINDOWS - 1 {
            return std::array::from_fn(|edge| (sides[edge % 2] - sides[0].min(sides[1])) / 2.0);
        }
        let (share, chosen) = if window < 16 { (EDGES[0], window) } else { (EDGES[1], window - 15) };
        std::array::from_fn(|edge| if chosen >> edge & 1 == 1 { share * sides[edge % 2] } else { 0.0 })
    }

    /// The mean brightness of every cell of a window cut into a grid.
    fn cells(&self, window: usize, columns: usize, rows: usize) -> Vec<f64> {
        let (width, height) = (self.width as f64, self.height as f64);
        let [left, top, right, bottom] = self.edges(window);
        let cell_width = (width - left - right) / columns as f64;
        let cell_height = (height - top - bottom) / rows as f64;
        let corners: Vec<f64> = (0..=rows)
            .flat_map(|row| {
                (0..=columns).map(move |column| (left + column as f64 * cell_width, top + row as f64 * cell_height))
            })
            .map(|(x, y)| self.at(x, y))
            .collect();
        let corner = |row: usize, column: usize| corners[row * (columns + 1) + column];
        (0..rows * columns)
            .map(|cell| (cell / columns, cell % columns))
            .map(|(row, column)| {
                corner(row + 1, column + 1) - corner(row, column + 1) - corner(row + 1, column) + corner(row, column)
            })
            .map(|sum| sum / (cell_width * cell_height))
            .collect()
    }

    /// Whether each cell is brighter than the next, across and then down.
    fn differences<const WORDS: usize>(&self, window: usize, side: usize) -> [u64; WORDS] {
        let (across, down) = (self.cells(window, side + 1, side), self.cells(window, side, side + 1));
        let mut bits = [0; WORDS];
        for cell in 0..side * side {
            let (row, column) = (cell / side, cell % side);
            let here = row * (side + 1) + column;
            bits[cell / 64] |= ((across[here] > across[here + 1]) as u64) << (cell % 64);
            bits[WORDS / 2 + cell / 64] |= ((down[cell] > down[cell + side]) as u64) << (cell % 64);
        }
        bits
    }
}

impl Picture {
    pub fn new(pixels: &[u8], width: usize, height: usize) -> Self {
        let sums = Sums::new(pixels, width, height);
        Self { coarse: std::array::from_fn(|window| sums.differences(window, COARSE)), sums }
    }

    pub fn hash(&self, window: usize) -> Hash {
        let cells = self.sums.cells(window, FINE, FINE);
        let mean = |places: &mut dyn Iterator<Item = usize>| places.map(|at| cells[at]).sum::<f64>() / FINE as f64;
        let rows: Vec<f64> = (0..FINE).map(|row| mean(&mut (row * FINE..(row + 1) * FINE))).collect();
        let columns: Vec<f64> = (0..FINE).map(|column| mean(&mut (column..FINE * FINE).step_by(FINE))).collect();
        Hash {
            fine: self.sums.differences(window, FINE),
            cells: std::array::from_fn(|cell| cells[cell] as f32),
            details: std::array::from_fn(|cell| (cells[cell] - rows[cell / FINE] - columns[cell % FINE]) as f32),
        }
    }
}

/// How far apart two windows are.
#[derive(Clone, Copy)]
pub struct Difference {
    /// Of the fine hash's 512 bits, how many differ.
    pub distance: u32,
    /// The cosine between the steps of brightness from cell to cell. Unlike the bits it weighs an
    /// edge over the slope of a sky, which any two pictures of a sky share.
    pub likeness: f64,
    /// The same of the details alone.
    pub detail_likeness: f64,
}

/// The cosine between the steps from cell to cell, across and down.
fn cosine_of_steps(left: &[f32; FINE * FINE], right: &[f32; FINE * FINE]) -> f64 {
    let (mut product, mut left_square, mut right_square) = (0.0, 0.0, 0.0);
    for cell in 0..FINE * FINE {
        for (next, is_inside) in [(cell + 1, cell % FINE + 1 < FINE), (cell + FINE, cell / FINE + 1 < FINE)] {
            if is_inside {
                let (left, right) = ((left[next] - left[cell]) as f64, (right[next] - right[cell]) as f64);
                product += left * right;
                left_square += left * left;
                right_square += right * right;
            }
        }
    }
    product / (left_square * right_square).sqrt().max(1.0)
}

impl Difference {
    pub fn new(left: &Hash, right: &Hash) -> Self {
        Self {
            distance: left.fine.iter().zip(&right.fine).map(|(left, right)| (left ^ right).count_ones()).sum(),
            likeness: cosine_of_steps(&left.cells, &right.cells),
            detail_likeness: cosine_of_steps(&left.details, &right.details),
        }
    }

    pub fn is_same(&self) -> bool {
        self.distance <= 120 && self.likeness >= 0.8 && self.detail_likeness >= 0.7
    }

    /// Of these most are other pictures, but copies cut further are among them.
    pub fn is_borderline(&self) -> bool {
        self.distance <= 130 && self.likeness >= 0.6
    }
}

/// Decodes the brightness alone, at the smallest scale that is still fine enough.
pub fn decode(jpeg: &[u8], decompressor: &mut Decompressor) -> Result<Picture> {
    let header = decompressor.read_header(jpeg)?;
    let shorter = header.width.min(header.height);
    let factor = [ScalingFactor::ONE_EIGHTH, ScalingFactor::ONE_QUARTER, ScalingFactor::ONE_HALF]
        .into_iter()
        .find(|factor| factor.scale(shorter) >= SHORTEST_SIDE)
        .unwrap_or(ScalingFactor::ONE);
    decompressor.set_scaling_factor(factor)?;
    let (width, height) = (factor.scale(header.width), factor.scale(header.height));
    ensure!(width > 0 && height > 0, "an empty picture");
    let mut pixels = vec![0; width * height];
    let image = Image { pixels: pixels.as_mut_slice(), width, pitch: width, height, format: PixelFormat::GRAY };
    decompressor.decompress(jpeg, image)?;
    Ok(Picture::new(&pixels, width, height))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A picture whose brightness at a point, both from 0 to 1, is `shade`.
    fn draw(width: usize, height: usize, shade: impl Fn(f64, f64) -> f64) -> Picture {
        let pixels: Vec<u8> = (0..width * height)
            .map(|at| ((at % width) as f64 / width as f64, (at / width) as f64 / height as f64))
            .map(|(x, y)| (shade(x, y) * 255.0) as u8)
            .collect();
        Picture::new(&pixels, width, height)
    }

    fn is_same(left: &Picture, right: &Picture) -> bool {
        (0..WINDOWS).any(|window| Difference::new(&left.hash(0), &right.hash(window)).is_same())
    }

    #[test]
    fn a_smaller_darker_cut_copy_is_the_same_picture() {
        let shade = |x: f64, y: f64| 0.5 + 0.25 * (9.0 * x + 4.0 * y).sin() + 0.25 * (5.0 * x * y - 11.0 * y).cos();
        let copy = draw(150, 100, |x, y| 0.7 * shade(0.05 + 0.9 * x, 0.05 + 0.9 * y));
        assert!(is_same(&copy, &draw(600, 400, shade)));
    }

    #[test]
    fn two_skies_with_other_birds_are_not() {
        let sky = |bird_x: f64, bird_y: f64| {
            draw(300, 200, move |x, y| {
                let is_bird = (x - bird_x).abs() < 0.05 && (y - bird_y).abs() < 0.05;
                if is_bird { 0.0 } else { 0.4 + 0.3 * y + 0.1 * x }
            })
        };
        let (left, right) = (sky(0.3, 0.3), sky(0.7, 0.6));
        assert!(Difference::new(&left.hash(0), &right.hash(0)).distance < 90);
        assert!(!is_same(&left, &right));
    }
}
