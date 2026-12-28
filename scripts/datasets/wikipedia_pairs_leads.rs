//! The leads of one edition, kept in a scratch file and found by page.
//!
//! File: scripts/datasets/wikipedia_pairs_leads.rs
//! Author: Ash Vardanian
//! Date: December 27, 2026

use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};

use memmap2::Mmap;

use crate::Failure;
use crate::wikipedia_pairs_source::page_of;

#[derive(Clone, Copy)]
pub struct Lead {
    pub key: u128,
    pub item: u32,
    pub is_held_out: bool,
    title: u16,
    text: u16,
    first: u64,
}

impl Lead {
    fn page(&self) -> u32 {
        page_of(self.key).page
    }
}

pub struct LeadWriter {
    path: PathBuf,
    file: BufWriter<File>,
    size: u64,
    leads: Vec<Lead>,
}

/// Leads sorted by page.
pub struct Leads {
    texts: Mmap,
    pub by_page: Vec<Lead>,
}

impl LeadWriter {
    pub fn new(path: &Path) -> Result<Self, Failure> {
        Ok(Self { path: path.into(), file: BufWriter::new(File::create(path)?), size: 0, leads: Vec::new() })
    }

    pub fn push(&mut self, key: u128, item: u32, is_held_out: bool, title: &str, text: &str) -> Result<(), Failure> {
        self.file.write_all(title.as_bytes())?;
        self.file.write_all(text.as_bytes())?;
        let (title, text) = (u16::try_from(title.len())?, u16::try_from(text.len())?);
        self.leads.push(Lead { key, item, is_held_out, title, text, first: self.size });
        self.size += u64::from(title) + u64::from(text);
        Ok(())
    }

    pub fn finish(mut self) -> Result<Leads, Failure> {
        self.file.flush()?;
        self.leads.sort_unstable_by_key(Lead::page);
        // SAFETY: nothing else writes to this program's scratch file.
        let texts = unsafe { Mmap::map(&File::open(&self.path)?)? };
        Ok(Leads { texts, by_page: self.leads })
    }
}

impl Leads {
    pub fn find(&self, page: u32) -> Option<u32> {
        self.by_page.binary_search_by_key(&page, Lead::page).ok().map(|at| at as u32)
    }

    /// The title and the text of a lead.
    pub fn texts(&self, at: u32) -> (&str, &str) {
        let lead = self.by_page[at as usize];
        let title = lead.first as usize;
        let text = title + lead.title as usize;
        let read = |range| std::str::from_utf8(&self.texts[range]).expect("a text this program wrote");
        (read(title..text), read(text..text + lead.text as usize))
    }
}
