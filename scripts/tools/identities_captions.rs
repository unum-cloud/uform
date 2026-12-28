//! Removes listed captions from the lists they stand in, each with its language, and leaves the
//! rows where they are.
//!
//! File: scripts/tools/identities_captions.rs
//! Author: Ash Vardanian
//! Date: December 27, 2026

use std::borrow::Cow;
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::path::PathBuf;
use std::sync::Arc;

use anyhow::{Context, Result, bail, ensure};
use arrow::array::{Array, ArrayRef, AsArray, BooleanArray, ListArray, RecordBatch, RecordBatchOptions, StringArray};
use arrow::buffer::OffsetBuffer;
use arrow::compute::filter;
use arrow::datatypes::{DataType, Field, FieldRef, Schema};
use corpus_tools::character_references;

use crate::identities_withhold::read_list;

/// What one row loses.
#[derive(Default)]
pub struct Listed {
    pub fingerprint: String,
    pub captions: BTreeSet<Caption>,
}

#[derive(PartialEq, Eq, PartialOrd, Ord)]
pub struct Caption {
    /// The start of the names of both its columns, such as `translategemma27b`.
    pub model: String,
    pub language: String,
    pub text: String,
}

/// The captions to remove of each shard, by their rows.
pub type Captions = HashMap<String, BTreeMap<usize, Listed>>;
/// The changed columns of each row group that has some, with all of its rows.
pub type Edits = BTreeMap<usize, RecordBatch>;

pub fn read_captions(lists: &[PathBuf]) -> Result<Captions> {
    let mut captions = Captions::new();
    for list in lists {
        for line in read_list(list, ["shard", "row", "row_sha256", "model", "language", "text"])? {
            let [shard, row, fingerprint, model, language, text] = line;
            let place = format!("row {row} of {shard}");
            let row = row.parse().with_context(|| format!("{}: row {row:?}", list.display()))?;
            let listed = captions.entry(shard).or_default().entry(row).or_default();
            ensure!(listed.captions.is_empty() || listed.fingerprint == fingerprint, "{place} has two fingerprints");
            listed.fingerprint = fingerprint;
            ensure!(listed.captions.insert(Caption { model, language, text }), "{place} lists a caption twice");
        }
    }
    Ok(captions)
}

/// The list without the elements at these places, counted from its first one.
fn without(list: &ListArray, dropped: &BTreeSet<usize>) -> Result<ListArray> {
    let offsets = list.value_offsets();
    let (first, count) = (offsets[0] as usize, (offsets[list.len()] - offsets[0]) as usize);
    let kept: BooleanArray = (0..count).map(|at| Some(!dropped.contains(&at))).collect();
    let lengths = offsets.windows(2).map(|ends| {
        let (start, end) = (ends[0] as usize - first, ends[1] as usize - first);
        end - start - dropped.range(start..end).count()
    });
    let values = filter(&list.values().slice(first, count), &kept)?;
    let field = match list.data_type() {
        DataType::List(field) => field.clone(),
        kind => bail!("{kind} is no list"),
    };
    Ok(ListArray::try_new(field, OffsetBuffer::from_lengths(lengths), values, list.nulls().cloned())?)
}

/// The changed columns of the batch, whose first row is the shard's row `first`.
///
/// Refuses it unless each listed caption stands there once, and every caption has its language.
pub fn remove(batch: &RecordBatch, first: usize, listed: &BTreeMap<usize, Listed>) -> Result<RecordBatch> {
    let listed: Vec<_> = listed.range(first..first + batch.num_rows()).collect();
    let models: BTreeSet<_> =
        listed.iter().flat_map(|(_, row)| &row.captions).map(|caption| caption.model.as_str()).collect();
    let mut columns: Vec<(String, ArrayRef)> = Vec::new();
    for model in models {
        let names = ["captions", "languages"].map(|kind| format!("{model}_{kind}"));
        let find = |name: &String| -> Result<_> {
            let list = batch.column_by_name(name).and_then(|column| column.as_list_opt::<i32>());
            let list = list.with_context(|| format!("it has no lists {name}"))?;
            let texts = list.values().as_string_opt::<i32>();
            Ok((list, texts.with_context(|| format!("{name} lists no text"))?))
        };
        let ((captions, texts), (languages, codes)) = (find(&names[0])?, find(&names[1])?);
        let (text_offsets, code_offsets) = (captions.value_offsets(), languages.value_offsets());
        let row_of = |offsets: &[i32], row: usize| offsets[row] as usize..offsets[row + 1] as usize;
        for row in 0..batch.num_rows() {
            ensure!(
                row_of(text_offsets, row).len() == row_of(code_offsets, row).len(),
                "the {model} captions of row {} do not match their languages",
                first + row
            );
        }
        let mut dropped = BTreeSet::new();
        for (row, wanted) in &listed {
            let (texts_at, codes_at) = (row_of(text_offsets, *row - first), row_of(code_offsets, *row - first));
            for caption in wanted.captions.iter().filter(|caption| caption.model == model) {
                let places: Vec<_> = texts_at
                    .clone()
                    .zip(codes_at.clone())
                    .filter(|&(text, code)| texts.value(text) == caption.text && codes.value(code) == caption.language)
                    .collect();
                let [(place, _)] = places[..] else {
                    bail!("row {row} holds the listed {model} caption in {} {} times", caption.language, places.len());
                };
                dropped.insert(place - text_offsets[0] as usize);
            }
        }
        for (name, list) in names.into_iter().zip([captions, languages]) {
            columns.push((name, Arc::new(without(list, &dropped)?)));
        }
    }
    let fields = columns.iter().map(|(name, _)| batch.schema().field_with_name(name).cloned());
    let schema = Schema::new(fields.collect::<Result<Vec<_>, _>>()?);
    Ok(RecordBatch::try_new(schema.into(), columns.into_iter().map(|(_, column)| column).collect())?)
}

/// The caption columns of a picture or a clip.
pub fn is_caption_column(field: &Field) -> bool {
    let is_named = ["caption", "grounding"].iter().any(|name| field.name().contains(name));
    is_named && matches!(field.data_type(), DataType::List(element) if element.data_type() == &DataType::Utf8)
}

/// The columns that hold character references, with those read, and how many texts had some.
pub fn read_references(batch: &RecordBatch) -> Result<(RecordBatch, usize)> {
    let (mut changed, mut columns) = (0, Vec::new());
    for (field, column) in batch.schema().fields().iter().zip(batch.columns()) {
        let list = column.as_list_opt::<i32>();
        let texts = list.map_or(column, |list| list.values()).as_string_opt::<i32>();
        let texts = texts.with_context(|| format!("its column {} holds no texts", field.name()))?;
        let before = changed;
        let mut read = |text| match character_references::read(text) {
            Some(read) => {
                changed += 1;
                Cow::from(read)
            }
            None => Cow::from(text),
        };
        let mut column: ArrayRef = Arc::new(texts.iter().map(|text| text.map(&mut read)).collect::<StringArray>());
        if changed == before {
            continue;
        }
        if let (Some(list), DataType::List(element)) = (list, field.data_type()) {
            column =
                Arc::new(ListArray::try_new(element.clone(), list.offsets().clone(), column, list.nulls().cloned())?);
        }
        columns.push((field.clone(), column));
    }
    let (fields, columns): (Vec<_>, _) = columns.into_iter().unzip();
    let options = RecordBatchOptions::new().with_row_count(Some(batch.num_rows()));
    Ok((RecordBatch::try_new_with_options(Arc::new(Schema::new(fields)), columns, &options)?, changed))
}

/// The columns of both, and those of the second where both have one.
pub fn merge(first: &RecordBatch, second: &RecordBatch) -> Result<RecordBatch> {
    let schema = first.schema();
    let is_kept = |field: &&FieldRef| second.column_by_name(field.name()).is_none();
    let kept = schema.fields().iter().filter(is_kept).map(|field| (field.clone(), first[field.name()].clone()));
    let schema = second.schema();
    let new = schema.fields().iter().cloned().zip(second.columns().iter().cloned());
    let (fields, columns): (Vec<_>, _) = kept.chain(new).unzip();
    Ok(RecordBatch::try_new(Arc::new(Schema::new(fields)), columns)?)
}

/// The batch with the changed columns in their old places.
pub fn replace(batch: &RecordBatch, changed: &RecordBatch) -> Result<RecordBatch> {
    let schema = batch.schema();
    let columns = schema.fields().iter().zip(batch.columns());
    let columns = columns.map(|(field, old)| changed.column_by_name(field.name()).unwrap_or(old).clone());
    Ok(RecordBatch::try_new(schema.clone(), columns.collect())?)
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;
    use std::fs::File;
    use std::path::Path;
    use std::sync::Mutex;

    use arrow::array::{BinaryArray, ListBuilder, StringBuilder};
    use bytes::Bytes;
    use corpus_tools::rows::name_rows;
    use parquet::arrow::ArrowWriter;
    use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;

    use super::*;
    use crate::identities_store::{self, Store};
    use crate::{Pass, Total};

    const KEY: &str = "set/v1/train/all-00000.parquet";
    const ROWS: [&str; 4] = ["ab", "c", "abc", "ab"];

    fn lists(rows: &[&str], suffix: &str) -> ArrayRef {
        let mut lists = ListBuilder::new(StringBuilder::new());
        for row in rows {
            lists.append_value(row.chars().map(|letter| Some(format!("{letter}{suffix}"))));
        }
        Arc::new(lists.finish())
    }

    /// Two row groups of two rows, in which each letter is a language with a caption.
    fn write_shard(folder: &Path, languages: &[&str]) -> Bytes {
        write_shard_with(folder, languages, " caption")
    }

    fn write_shard_with(folder: &Path, languages: &[&str], suffix: &str) -> Bytes {
        let pictures = ROWS.map(str::as_bytes).to_vec();
        let batch = RecordBatch::try_from_iter([
            ("jpg", Arc::new(BinaryArray::from(pictures)) as ArrayRef),
            ("english", Arc::new(StringArray::from(vec!["one", "two", "three", "four"]))),
            ("small_captions", lists(&ROWS, " caption")),
            ("small_languages", lists(languages, "")),
            ("large_captions", lists(&ROWS, suffix)),
            ("large_languages", lists(&ROWS, "")),
        ]);
        let batch = batch.unwrap();
        let path = folder.join("in").join(KEY);
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        let mut writer = ArrowWriter::try_new(File::create(&path).unwrap(), batch.schema(), None).unwrap();
        for start in [0, 2] {
            writer.write(&batch.slice(start, 2)).unwrap();
            writer.flush().unwrap();
        }
        writer.close().unwrap();
        identities_store::map(&path).unwrap()
    }

    fn list(folder: &Path, captions: &[(usize, &str)]) -> Captions {
        let rows: BTreeSet<_> = captions.iter().map(|(row, _)| *row).collect();
        let names = name_rows(&folder.join("in").join(KEY), &rows.into_iter().collect::<Vec<_>>()).unwrap();
        let mut listed = BTreeMap::<usize, Listed>::new();
        for &(row, language) in captions {
            let caption =
                Caption { model: "small".into(), language: language.into(), text: format!("{language} caption") };
            let row_listed = listed.entry(row).or_default();
            row_listed.fingerprint = names[&row].fingerprint.clone();
            row_listed.captions.insert(caption);
        }
        HashMap::from([(KEY.into(), listed)])
    }

    fn run(folder: &Path, captions: Captions, cut: BTreeMap<usize, String>) -> Result<(Bytes, Total)> {
        let store = Store::Folder { input: folder.join("in"), output: folder.join("out") };
        let object = store.find(KEY)?.unwrap();
        let pass = Pass {
            store,
            cuts: if cut.is_empty() { HashMap::new() } else { HashMap::from([(KEY.into(), cut)]) },
            captions,
            additions: HashMap::new(),
            reads_references: true,
            prefixes: Vec::new(),
            renamed: HashMap::new(),
            text: None,
            state: folder.into(),
            dry_run: false,
            finished: HashMap::new(),
            journal: Mutex::new(File::create(folder.join("journal"))?),
        };
        let (_, total) = pass.handle(&object)?;
        Ok((identities_store::map(&folder.join("out").join(KEY))?, total))
    }

    fn read(shard: &Bytes) -> RecordBatch {
        let builder = ParquetRecordBatchReaderBuilder::try_new(shard.clone()).unwrap();
        let schema = builder.schema().clone();
        let batches: Vec<_> = builder.build().unwrap().map(Result::unwrap).collect();
        arrow::compute::concat_batches(&schema, &batches).unwrap()
    }

    #[test]
    fn a_row_that_loses_captions_stays_in_its_place() {
        let folder = tempfile::tempdir().unwrap();
        let old = write_shard(folder.path(), &ROWS);
        let (new, total) = run(folder.path(), list(folder.path(), &[(2, "b")]), BTreeMap::new()).unwrap();
        assert_eq!((total.edited, total.captions, total.extended), (1, 1, 1));
        let batch = read(&new);
        assert_eq!(&batch["small_captions"], &lists(&["ab", "c", "ac", "ab"], " caption"));
        assert_eq!(&batch["small_languages"], &lists(&["ab", "c", "ac", "ab"], ""));
        for name in ["jpg", "english", "large_captions", "large_languages"] {
            assert_eq!(&batch[name], &read(&old)[name], "{name}");
        }

        // The shard has names now, so nothing but the lists of the other row group changes
        std::fs::copy(folder.path().join("out").join(KEY), folder.path().join("in").join(KEY)).unwrap();
        let (newer, _) = run(folder.path(), list(folder.path(), &[(1, "c")]), BTreeMap::new()).unwrap();
        let newer_batch = read(&newer);
        assert_eq!(&newer_batch["small_captions"], &lists(&["ab", "", "ac", "ab"], " caption"));
        assert_eq!(&newer_batch["small_languages"], &lists(&["ab", "", "ac", "ab"], ""));
        assert_eq!(newer_batch["small_captions"].null_count(), 0);
        assert_eq!((&newer_batch["item"], &newer_batch["source"]), (&batch["item"], &batch["source"]));
        let group = |shard: &Bytes| {
            let shard = ParquetRecordBatchReaderBuilder::try_new(shard.clone()).unwrap();
            shard.metadata().row_group(1).columns().iter().map(|chunk| chunk.byte_range()).collect::<Vec<_>>()
        };
        assert_eq!(group(&newer), group(&new));
    }

    #[test]
    fn captions_that_stay_are_read_as_characters() {
        let folder = tempfile::tempdir().unwrap();
        write_shard_with(folder.path(), &ROWS, " d&#39;un");
        let captions = list(folder.path(), &[(2, "b")]);
        let cut = BTreeMap::from([(
            3,
            name_rows(&folder.path().join("in").join(KEY), &[3]).unwrap()[&3].fingerprint.clone(),
        )]);
        let (new, total) = run(folder.path(), captions, cut).unwrap();
        assert_eq!((total.withheld, total.captions, total.references), (1, 1, 6));
        assert_eq!(&read(&new)["large_captions"], &lists(&["ab", "c", "abc"], " d'un"));
        assert_eq!(&read(&new)["small_captions"], &lists(&["ab", "c", "ac"], " caption"));
    }

    #[test]
    fn a_shard_loses_rows_and_captions_in_one_write() {
        let folder = tempfile::tempdir().unwrap();
        let old = write_shard(folder.path(), &ROWS);
        let captions = list(folder.path(), &[(0, "a"), (1, "c")]);
        let cut = BTreeMap::from([(0, captions[KEY][&0].fingerprint.clone())]);
        let (new, total) = run(folder.path(), captions, cut).unwrap();
        assert_eq!((total.withheld, total.edited, total.captions), (1, 1, 1));
        let batch = read(&new);
        assert_eq!(&batch["small_captions"], &lists(&["", "abc", "ab"], " caption"));
        assert_eq!(&batch["small_languages"], &lists(&["", "abc", "ab"], ""));
        assert_eq!(&batch["english"], &read(&old)["english"].slice(1, 3));

        let record = folder.path().join("out").join(crate::identities_withhold::record_key(KEY).unwrap());
        assert_eq!(&read(&identities_store::map(&record).unwrap())["small_captions"], &lists(&["ab"], " caption"));
    }

    #[test]
    fn a_shard_that_differs_from_the_list_is_left_alone() {
        let folder = tempfile::tempdir().unwrap();
        let refusal = |captions| {
            let error = run(folder.path(), captions, BTreeMap::new()).err().unwrap().to_string();
            assert!(!folder.path().join("out").exists());
            error
        };
        write_shard(folder.path(), &ROWS);
        assert!(refusal(list(folder.path(), &[(0, "a"), (1, "z")])).contains("0 times"));
        let mut changed = list(folder.path(), &[(0, "a")]);
        changed.get_mut(KEY).unwrap().get_mut(&0).unwrap().fingerprint = "0123456789abcdef".into();
        assert!(refusal(changed).contains("in the list"));
        write_shard(folder.path(), &["ab", "cd", "abc", "ab"]);
        assert!(refusal(list(folder.path(), &[(0, "a")])).contains("do not match their languages"));
    }
}
