//! Finds the training rows that hold a text of a frozen test, near copies included.
//!
//! File: scripts/tools/check_shards_against_tests.rs
//! Author: Ash Vardanian
//! Date: December 27, 2026

mod overlap_check_index;
mod overlap_check_tests;
mod overlap_check_text;

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::ffi::OsString;
use std::fs::{self, File};
use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::{Context, Result};
use arrow::array::{Array, ArrayRef, AsArray, LargeStringArray};
use arrow::compute::cast;
use arrow::datatypes::{DataType, Field};
use clap::Parser;
use corpus_tools::{character_references, rows, shards};
use parquet::arrow::ProjectionMask;
use parquet::arrow::arrow_reader::{ArrowReaderMetadata, ParquetRecordBatchReaderBuilder};
use rayon::prelude::*;

use overlap_check_index::{COPY_WITH_OTHER_NUMBERS, DOCSTRING, Index, Match, PHRASE_IN_LONGER_TEXT};
use overlap_check_text::Folded;

/// A text found in more rows than this is a stock phrase, or a template of a code generator.
const RARE_ROWS: usize = 30;
/// Copies when the text is rare.
const WITHHELD_WHEN_RARE: [&str; 3] = [PHRASE_IN_LONGER_TEXT, DOCSTRING, COPY_WITH_OTHER_NUMBERS];
const TEMPLATE: &str = "generated code shared by many rows";
/// Tests of captions: such a sentence beside another picture, film or sound is no copy of the
/// test's item.
const CAPTION_TESTS: [&str; 11] = [
    "whoops",
    "aro-relation",
    "aro-attribution",
    "sugarcrepe",
    "flickr30k",
    "msr-vtt",
    "didemo-moments",
    "clotho",
    "audiocaps",
    "xm3600",
    "coco-sm-google",
];
/// A row with one of these shows a picture, a film or a sound.
const MEDIA_COLUMNS: [&str; 3] = ["tar_byte_offset", "mp4", "audio"];
const REPEATED_CAPTION: &str = "caption beside other media";
const PHRASE_BESIDE_MEDIA: &str = "phrase beside other media";

const DEFAULT_TESTS: &str = "miracl-ar,miracl-bn,miracl-de,miracl-en,miracl-es,miracl-fa,miracl-fi,miracl-fr,\
miracl-hi,miracl-id,miracl-ja,miracl-ko,miracl-ru,miracl-sw,miracl-te,miracl-th,miracl-yo,miracl-zh,code-c,\
code-c_sharp,code-cpp,code-go,code-java,code-javascript,code-php,code-python,code-ruby,code-rust,tatoeba,wikimatrix,\
scifact,nfcorpus,flores-map,flores-th-lo,whoops,aro-relation,aro-attribution,sugarcrepe,flickr30k,msr-vtt,\
didemo-moments,clotho,audiocaps,xm3600,coco-sm-google,constructed-long-copies-en,constructed-long-copies-ru,\
constructed-long-copies-th";

#[derive(Parser)]
#[command(about = "Finds the training rows that hold a text of a frozen test, near copies included")]
struct Arguments {
    /// Globs of training shards under the root, as `mr-tydi/**/*.parquet`
    #[arg(required = true)]
    shards: Vec<String>,
    /// Folder of the training sets, whose first level names the dataset
    #[arg(long)]
    root: PathBuf,
    /// Folder for `<dataset>.tsv`, the rows to cut, `rare/<dataset>.tsv`, more of them once every
    /// dataset is read, and `weak/<dataset>.tsv`; a dataset that has its file is left out
    #[arg(long)]
    output: PathBuf,
    #[arg(long, value_delimiter = ',', default_value = DEFAULT_TESTS)]
    tests: Vec<String>,
    /// Folder of the frozen tests
    #[arg(long)]
    evals: PathBuf,
    /// Folder of the MIRACL corpora, which part a passage's title from its text
    #[arg(long)]
    miracl_sources: PathBuf,
}

/// A column's strings, and for a list column the first string of each row.
struct TextColumn {
    strings: LargeStringArray,
    list_starts: Option<Vec<usize>>,
}

fn is_text(kind: &DataType) -> bool {
    match kind {
        DataType::Dictionary(_, value) => is_text(value),
        kind => kind.is_string(),
    }
}

fn is_text_column(field: &Field) -> bool {
    match field.data_type() {
        DataType::List(element) | DataType::LargeList(element) => is_text(element.data_type()),
        kind => is_text(kind),
    }
}

impl TextColumn {
    fn new(column: &ArrayRef) -> Result<Self> {
        let (values, list_starts) = if let Some(lists) = column.as_list_opt::<i32>() {
            (lists.values(), Some(lists.value_offsets().iter().map(|&start| start as usize).collect()))
        } else if let Some(lists) = column.as_list_opt::<i64>() {
            (lists.values(), Some(lists.value_offsets().iter().map(|&start| start as usize).collect()))
        } else {
            (column, None)
        };
        Ok(Self { strings: cast(values, &DataType::LargeUtf8)?.as_string::<i64>().clone(), list_starts })
    }

    fn row<'a>(&'a self, row: usize, texts: &mut Vec<&'a str>) {
        let places = match &self.list_starts {
            Some(starts) => starts[row]..starts[row + 1],
            None => row..row + 1,
        };
        texts.clear();
        texts.extend(places.filter(|&at| self.strings.is_valid(at)).map(|at| self.strings.value(at)));
    }
}

struct RowMatch {
    row: usize,
    role: String,
    found: Match,
}

/// A row group of a shard, the unit of parallel work.
struct Task {
    shard: usize,
    row_group: usize,
    first_row: usize,
}

fn scan(path: &Path, metadata: &ArrowReaderMetadata, task: &Task, index: &Index) -> Result<(usize, Vec<RowMatch>)> {
    let builder = ParquetRecordBatchReaderBuilder::new_with_metadata(File::open(path)?, metadata.clone());
    let fields = metadata.schema().fields();
    let mask = ProjectionMask::roots(
        builder.parquet_schema(),
        fields.iter().enumerate().filter(|(_, field)| is_text_column(field)).map(|(at, _)| at),
    );
    let reader = builder.with_projection(mask).with_row_groups(vec![task.row_group]).with_batch_size(4096).build()?;
    let (mut bytes, mut matches, mut first_row) = (0, Vec::new(), task.first_row);
    let mut folded = Folded::default();
    for batch in reader {
        let batch = batch?;
        let columns = batch.columns().iter().map(TextColumn::new).collect::<Result<Vec<_>>>()?;
        let batch_matches = matches.len();
        for (field, column) in batch.schema().fields().iter().zip(&columns) {
            let mut texts = Vec::new();
            for row in 0..batch.num_rows() {
                column.row(row, &mut texts);
                bytes += texts.iter().map(|text| text.len()).sum::<usize>();
                let read: Vec<_> = texts.iter().map(|text| character_references::read(text)).collect();
                let texts: Vec<_> =
                    texts.iter().zip(&read).map(|(text, read)| read.as_deref().unwrap_or(text)).collect();
                for found in index.matches(&texts, field.name() == "key", &mut folded) {
                    matches.push(RowMatch { row: first_row + row, role: field.name().clone(), found });
                }
            }
        }
        for RowMatch { row, found, .. } in &mut matches[batch_matches..] {
            let holds_function = |column: &TextColumn| {
                let mut texts = Vec::new();
                column.row(*row - first_row, &mut texts);
                index.holds_function(&found.label, &texts)
            };
            if found.weakness == Some(DOCSTRING) && columns.iter().any(holds_function) {
                found.weakness = None;
            }
        }
        first_row += batch.num_rows();
    }
    Ok((bytes, matches))
}

fn check_dataset(arguments: &Arguments, dataset: &str, paths: &[PathBuf], index: &Index) -> Result<()> {
    let start = Instant::now();
    let metadata = paths
        .par_iter()
        .map(|path| shards::retry(path, || Ok(ArrowReaderMetadata::load(&File::open(path)?, Default::default())?)));
    let metadata = metadata.collect::<Result<Vec<_>>>()?;
    let mut tasks = Vec::new();
    let mut row_count = 0;
    for (shard, footer) in metadata.iter().enumerate() {
        let mut first_row = 0;
        for (row_group, group) in footer.metadata().row_groups().iter().enumerate() {
            tasks.push(Task { shard, row_group, first_row });
            first_row += group.num_rows() as usize;
        }
        row_count += first_row;
    }
    let scanned = tasks.par_iter().with_max_len(1).map(|task| {
        let path = &paths[task.shard];
        shards::retry(path, || scan(path, &metadata[task.shard], task, index))
    });
    let scanned = scanned.collect::<Result<Vec<_>>>()?;
    let bytes: usize = scanned.iter().map(|(bytes, _)| bytes).sum();

    let mut found = BTreeMap::<usize, Vec<RowMatch>>::new();
    for (task, (_, matches)) in tasks.iter().zip(scanned) {
        found.entry(task.shard).or_default().extend(matches);
    }
    found.retain(|_, matches| !matches.is_empty());
    let is_function = |label: &str| label.starts_with("code-") && label.contains(" item ");
    let mut functions = HashMap::<&str, HashSet<(usize, usize)>>::new();
    for (&shard, matches) in &found {
        for RowMatch { row, found, .. } in matches.iter().filter(|each| is_function(&each.found.label)) {
            functions.entry(&found.label).or_default().insert((shard, *row));
        }
    }
    let is_template = |label: &str| functions.get(label).is_some_and(|rows| rows.len() > RARE_ROWS);
    let is_caption = |label: &str| CAPTION_TESTS.contains(&label.split(' ').next().unwrap_or_default());

    let lists = found.par_iter().map(|(&shard, matches)| -> Result<_> {
        let path = &paths[shard];
        let has_media = metadata[shard].schema().fields().iter().any(|field| MEDIA_COLUMNS.contains(&&**field.name()));
        let rows: Vec<usize> = matches.iter().map(|each| each.row).collect::<BTreeSet<_>>().into_iter().collect();
        let names = shards::retry(path, || rows::name_rows(path, &rows))?;
        let weakness = |found: &Match| match found.weakness {
            _ if is_template(&found.label) => Some(TEMPLATE),
            None if has_media && is_caption(&found.label) => Some(REPEATED_CAPTION),
            Some(weakness) if has_media && WITHHELD_WHEN_RARE.contains(&weakness) => Some(PHRASE_BESIDE_MEDIA),
            weakness => weakness,
        };
        let real: HashSet<usize> =
            matches.iter().filter(|each| weakness(&each.found).is_none()).map(|each| each.row).collect();
        let shard = path.strip_prefix(&arguments.root)?.to_str().context("the path is not UTF-8")?;
        let (mut real_lines, mut weak_lines, mut tests) = (BTreeSet::new(), BTreeSet::new(), BTreeSet::new());
        for RowMatch { row, role, found } in matches {
            let (name, at) = (&names[row], row.to_string());
            let mut fields = vec![dataset, shard, &name.key, &name.fingerprint, role, &found.label, &found.share, &at];
            let mut line = String::new();
            if real.contains(row) {
                rows::write_line(&fields, &mut line);
                real_lines.insert(line);
                if weakness(found).is_none() {
                    tests.insert(found.label.clone());
                }
            } else {
                fields.extend(weakness(found));
                rows::write_line(&fields, &mut line);
                weak_lines.insert(line);
            }
        }
        Ok((real.len(), rows.len() - real.len(), real_lines, weak_lines, tests))
    });
    let lists = lists.collect::<Result<Vec<_>>>()?;
    let header = "dataset\tshard\tkey\trow_sha256\trole\ttest\tshare\trow";
    let (mut real, mut weak) = (format!("{header}\n"), format!("{header}\twhy\n"));
    let (mut real_rows, mut weak_rows, mut tests) = (0, 0, BTreeSet::new());
    for (real_count, weak_count, real_lines, weak_lines, labels) in lists {
        real_rows += real_count;
        weak_rows += weak_count;
        real.extend(real_lines);
        weak.extend(weak_lines);
        tests.extend(labels);
    }
    let mut totals = BTreeMap::<&str, usize>::new();
    for label in &tests {
        *totals.entry(label.split(' ').next().unwrap()).or_default() += 1;
    }
    let totals: Vec<String> = totals.iter().map(|(test, count)| format!("{test} {count}")).collect();
    fs::write(shards::list_path(&arguments.output.join("weak"), dataset), &weak)?;
    fs::write(shards::list_path(&arguments.output, dataset), &real)?;
    println!(
        "{dataset}\t{}\t{row_count}\t{:.0}\t{real_rows}\t{weak_rows}\t{:.0}\t{}\t{}",
        paths.len(),
        bytes as f64 / 1e6,
        start.elapsed().as_secs_f64(),
        real.len() + weak.len(),
        totals.join(", ")
    );
    Ok(())
}

/// Lists the weak matches of rare texts, counted over every dataset with a list in `output`.
fn list_rare(output: &Path) -> Result<()> {
    let lists = |folder: PathBuf| -> Result<Vec<(OsString, String)>> {
        let mut lists = Vec::new();
        for entry in fs::read_dir(folder)? {
            let entry = entry?;
            if entry.path().is_file() {
                lists.push((entry.file_name(), fs::read_to_string(entry.path())?));
            }
        }
        Ok(lists)
    };
    let (real, weak) = (lists(output.to_path_buf())?, lists(output.join("weak"))?);
    let mut rows = HashMap::<&str, HashSet<(&str, &str)>>::new();
    for line in real.iter().chain(&weak).flat_map(|(_, list)| list.lines().skip(1)) {
        let fields: Vec<_> = line.split('\t').collect();
        let rows = rows.entry(fields[5]).or_default();
        if rows.len() <= RARE_ROWS {
            rows.insert((fields[1], fields[7]));
        }
    }
    fs::create_dir_all(output.join("rare"))?;
    for (name, list) in &weak {
        let is_rare = |line: &&str| {
            let fields: Vec<_> = line.split('\t').collect();
            WITHHELD_WHEN_RARE.contains(&fields[8]) && rows[fields[5]].len() <= RARE_ROWS
        };
        let lines: Vec<_> = list.lines().take(1).chain(list.lines().skip(1).filter(is_rare)).collect();
        fs::write(output.join("rare").join(name), lines.join("\n") + "\n")?;
    }
    Ok(())
}

fn main() -> Result<()> {
    let arguments = Arguments::parse();
    let start = Instant::now();
    let datasets = shards::unchecked_datasets(&arguments.root, &arguments.shards, &arguments.output)?;
    fs::create_dir_all(arguments.output.join("weak"))?;

    let tests = arguments.tests.par_iter().map(|test| {
        overlap_check_tests::read_test(&arguments.evals.join(test), &arguments.miracl_sources)
            .with_context(|| test.clone())
    });
    let tests: Vec<_> = tests.collect::<Result<Vec<_>>>()?.into_iter().flatten().collect();
    let test_count = tests.len();
    let index = Index::new(tests);
    println!("{test_count} test texts, {} pieces, {:.1} s", index.piece_count(), start.elapsed().as_secs_f64());
    println!("dataset\tshards\trows\ttext MB\tto cut\tweak\tseconds\tbytes written\ttest texts found");
    for (dataset, paths) in &datasets {
        check_dataset(&arguments, dataset, paths, &index).with_context(|| dataset.clone())?;
    }
    list_rare(&arguments.output)?;
    println!("peak memory {}", shards::peak_memory()?);
    Ok(())
}
