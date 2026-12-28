//! Adds the rows of new lists to the end of the record of every row that held a test, and never
//! changes a line of it.
//!
//! File: scripts/tools/append_keys.rs
//! Author: Ash Vardanian
//! Date: December 27, 2026

use std::collections::HashSet;
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, ensure};
use clap::Parser;

/// Dataset, shard, key, fingerprint, role, test and share or distance; a list has the row and more
/// after them.
const FIELDS: usize = 7;

#[derive(Parser)]
#[command(about = "Adds the rows of new lists to the end of the record of every row that held a test")]
struct Arguments {
    /// The record, as `overlap-keys.tsv`
    record: PathBuf,
    /// Lists of `overlap-check` and `picture-check`
    #[arg(required = true)]
    lists: Vec<PathBuf>,
}

/// The records of a list, each cut to the first fields as they are written; a quoted field may hold
/// a line break.
fn first_fields(list: &str) -> Vec<&str> {
    let (mut records, mut start, mut end, mut fields, mut is_quoted) = (Vec::new(), 0, None, 0, false);
    for (at, byte) in list.bytes().enumerate() {
        match byte {
            b'"' => is_quoted = !is_quoted,
            b'\t' if !is_quoted => {
                fields += 1;
                if fields == FIELDS {
                    end = Some(at);
                }
            }
            b'\n' if !is_quoted => {
                records.push(&list[start..end.unwrap_or(at)]);
                (start, end, fields) = (at + 1, None, 0);
            }
            _ => {}
        }
    }
    records
}

fn read(path: &Path) -> Result<String> {
    fs::read_to_string(path).with_context(|| path.display().to_string())
}

fn main() -> Result<()> {
    let arguments = Arguments::parse();
    let record = read(&arguments.record)?;
    ensure!(record.ends_with('\n'), "the record's last line has no end");
    let mut known: HashSet<String> = first_fields(&record).into_iter().map(str::to_string).collect();
    let before = known.len();
    let mut added = String::new();
    for list in &arguments.lists {
        for line in first_fields(&read(list)?).into_iter().skip(1) {
            if known.insert(line.to_string()) {
                added.extend([line, "\n"]);
            }
        }
    }
    OpenOptions::new().append(true).open(&arguments.record)?.write_all(added.as_bytes())?;
    println!("{} lines added to {before}, {} bytes", known.len() - before, added.len());
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_quoted_key_with_a_line_break_is_one_record() {
        let list = "a\tb\t\"two\nlines\"\td\te\tf\t1.00\t17\na\tb\tc\td\te\tf\t0.90\n";
        assert_eq!(first_fields(list), ["a\tb\t\"two\nlines\"\td\te\tf\t1.00", "a\tb\tc\td\te\tf\t0.90"]);
    }
}
