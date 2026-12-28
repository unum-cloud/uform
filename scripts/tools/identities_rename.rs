//! Gives a text row its new name when references are read in the text that names it, and takes the
//! new name to every row that points at the old one.
//!
//! File: scripts/tools/identities_rename.rs
//! Author: Ash Vardanian
//! Date: December 28, 2026

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::path::Path;
use std::sync::Arc;

use anyhow::{Context, Result, ensure};
use arrow::array::{Array, ArrayRef, AsArray, FixedSizeBinaryArray, RecordBatch};
use parquet::arrow::ProjectionMask;
use parquet::arrow::arrow_reader::ArrowReaderMetadata;
use rayon::prelude::*;

use crate::identities_append::{self, COLUMNS};
use crate::identities_captions::{self, Edits};
use crate::identities_name::{Uuid, name_texts};
use crate::identities_store::{self, Object, Pieces};
use crate::{Pass, can_enter_a_batch, read_group};

/// The new name of every text that changes, by its old one.
pub type Renamed = HashMap<Uuid, Uuid>;

/// What the texts of one shard say before anything is written.
struct Found {
    key: String,
    /// The column read whose texts name the rows, or none where something else does.
    named_by: Option<String>,
    items: Vec<Uuid>,
    /// The sources that are not their row's own item.
    pointers: Vec<Uuid>,
    renamed: Renamed,
}

/// The dataset and the version, such as `mmarco/v2/`.
fn release(key: &str) -> String {
    key.split('/').take(2).map(|part| format!("{part}/")).collect()
}

fn uuids(batch: &RecordBatch, name: &str) -> Vec<Uuid> {
    batch[name].as_fixed_size_binary().iter().map(|uuid| uuid.unwrap().try_into().unwrap()).collect()
}

fn hexadecimal(uuid: &Uuid) -> String {
    uuid.iter().map(|byte| format!("{byte:02x}")).collect()
}

fn read_renamed(path: &Path) -> Result<Renamed> {
    let text = if path.exists() { std::fs::read_to_string(path)? } else { String::new() };
    let uuid = |digits: &str| u128::from_str_radix(digits, 16).map(u128::to_be_bytes);
    let line = |line: &str| {
        let (old, new) = line.split_once('\t').with_context(|| format!("{}: {line:?}", path.display()))?;
        Ok((uuid(old)?, uuid(new)?))
    };
    text.lines().map(line).collect()
}

impl Pass {
    /// The columns to read that were given with the shard's prefix.
    pub fn given_columns(&self, key: &str) -> Option<&[String]> {
        let is_given = |(prefix, columns): &&(String, Vec<String>)| !columns.is_empty() && key.starts_with(prefix);
        self.prefixes.iter().find(is_given).map(|(_, columns)| columns.as_slice())
    }

    /// The mask of these columns and of both names, and the row groups' pieces under it.
    fn read_with_names(
        &self,
        object: &Object,
        pieces: Pieces,
        old: &ArrowReaderMetadata,
        columns: &[String],
    ) -> Result<(Pieces, ProjectionMask)> {
        let names = columns.iter().map(String::as_str).chain(COLUMNS);
        let roots = names.map(|name| old.schema().index_of(name)).collect::<Result<Vec<_>, _>>()?;
        let mask = ProjectionMask::roots(old.parquet_schema(), roots);
        let groups: Vec<_> = (0..old.metadata().num_row_groups()).collect();
        Ok((self.read_columns(object, pieces, old, &mask, &groups)?, mask))
    }

    fn find_in(&self, object: &Object, columns: &[String]) -> Result<Found> {
        let (pieces, old, _) = self.read_footer(object)?;
        ensure!(!identities_append::target(&old)?.adds, "its rows have to be named first");
        let (pieces, mask) = self.read_with_names(object, pieces, &old, columns)?;
        let (mut items, mut pointers, mut renamed) = (Vec::new(), Vec::new(), Renamed::new());
        let mut matches = vec![0; columns.len()];
        for group in 0..old.metadata().num_row_groups() {
            let batch = read_group(&pieces, &old, &mask, group)?;
            let (group_items, sources) = (uuids(&batch, COLUMNS[0]), uuids(&batch, COLUMNS[1]));
            for (name, matches) in columns.iter().zip(&mut matches) {
                let column = &batch[name.as_str()];
                // A text that may be missing names nothing
                if column.null_count() > 0 {
                    continue;
                }
                let texts = RecordBatch::try_from_iter([(name, column.clone())])?;
                let (read, _) = identities_captions::read_references(&texts)?;
                let new_names = name_texts(read.column_by_name(name).unwrap_or(column))?;
                for ((old_name, new_name), item) in name_texts(column)?.into_iter().zip(new_names).zip(&group_items) {
                    *matches += (old_name == *item) as usize;
                    if old_name == *item && new_name != old_name {
                        renamed.insert(old_name, new_name);
                    }
                }
            }
            pointers
                .extend(sources.iter().zip(&group_items).filter(|(source, item)| source != item).map(|(uuid, _)| uuid));
            items.extend(group_items);
        }
        let (&most, name) = matches.iter().zip(columns).max_by_key(|(matches, _)| **matches).context("no columns")?;
        ensure!(most == 0 || most == items.len(), "{} rows are not named by their {name}", items.len() - most);
        let named_by = (most > 0).then(|| name.clone());
        // Without such a column a source is no text's name, as an article's is not
        if named_by.is_none() {
            pointers.clear();
        }
        Ok(Found { key: object.key.clone(), named_by, items, pointers, renamed })
    }

    /// Refuses a run that leaves out a shard of a release it reads, as its rows may point at the
    /// others.
    fn check_whole(&self, shards: &[Object]) -> Result<()> {
        let given = shards.iter().filter(|object| self.given_columns(&object.key).is_some());
        for release in given.map(|object| release(&object.key)).collect::<BTreeSet<_>>() {
            let objects = self.store.list(&release)?;
            let mut keys = objects.iter().map(|object| &object.key).filter(|key| can_enter_a_batch(key));
            let left = keys.find(|key| self.given_columns(key).is_none());
            ensure!(left.is_none(), "{} is left out: give {release} whole, with its columns", left.unwrap());
        }
        Ok(())
    }

    /// Reads the shards that have columns given, saves which names change, and refuses them all if
    /// a row would point at nothing.
    pub fn find_renamed(&self, shards: &[Object]) -> Result<Renamed> {
        self.check_whole(shards)?;
        let path = self.state.join("renamed.tsv");
        let mut renamed = read_renamed(&path)?;
        let find = |object: &Object| {
            let columns = self.given_columns(&object.key)?;
            Some(self.find_in(object, columns).with_context(|| object.key.clone()))
        };
        let found: Vec<_> = shards.par_iter().with_max_len(1).filter_map(find).collect::<Result<_>>()?;
        found.iter().for_each(|found| renamed.extend(&found.renamed));

        let mut releases: BTreeMap<_, Vec<_>> = BTreeMap::new();
        for found in &found {
            releases.entry(release(&found.key)).or_default().push(found);
        }
        println!("release\tcolumns read\titem made from\tnames changed");
        let new_name = |uuid: &Uuid| *renamed.get(uuid).unwrap_or(uuid);
        for (release, found) in releases {
            let columns: BTreeSet<_> = found.iter().filter_map(|found| self.given_columns(&found.key)).collect();
            let columns: Vec<_> = columns.into_iter().map(|columns| columns.join(",")).collect();
            let named_by: BTreeSet<_> =
                found.iter().map(|found| found.named_by.as_deref().unwrap_or("no column read")).collect();
            let changed: HashSet<_> = found.iter().flat_map(|found| found.renamed.keys()).collect();
            let named_by = Vec::from_iter(named_by).join(" ");
            println!("{release}\t{}\t{named_by}\t{}", columns.join(" "), changed.len());

            let (named, others): (Vec<_>, Vec<_>) = found.into_iter().partition(|found| found.named_by.is_some());
            for Found { key, items, .. } in others {
                let is_kept = items.iter().all(|item| !renamed.contains_key(item));
                ensure!(is_kept, "{key}: a text that names a row is in a column that is not read");
            }
            let items: HashSet<_> = named.iter().flat_map(|found| &found.items).map(new_name).collect();
            for Found { key, pointers, .. } in named {
                let lost = pointers.iter().find(|source| !items.contains(&new_name(source)));
                ensure!(lost.is_none(), "{key}: the source {} is no item of these shards", hexadecimal(lost.unwrap()));
            }
        }
        if !self.dry_run {
            let mut lines: Vec<_> =
                renamed.iter().map(|(old, new)| format!("{}\t{}\n", hexadecimal(old), hexadecimal(new))).collect();
            lines.sort();
            identities_store::write_whole(&path, lines.concat().as_bytes())?;
        }
        Ok(renamed)
    }

    /// Replaces the names that changed in both columns, and returns how many rows had some.
    pub fn rename(
        &self,
        object: &Object,
        pieces: Pieces,
        old: &ArrowReaderMetadata,
        cut: Option<&BTreeMap<usize, String>>,
        edits: &mut Edits,
    ) -> Result<usize> {
        if self.renamed.is_empty() || self.given_columns(&object.key).is_none() {
            return Ok(0);
        }
        let (pieces, mask) = self.read_with_names(object, pieces, old, &[])?;
        let mut count = 0;
        for (group, rows) in identities_append::groups(old.metadata()).into_iter().enumerate() {
            let batch = read_group(&pieces, old, &mask, group)?;
            let schema = batch.schema();
            let names: Vec<_> = schema.fields().iter().map(|field| uuids(&batch, field.name())).collect();
            let is_renamed = |row: usize| names.iter().any(|uuids| self.renamed.contains_key(&uuids[row]));
            let is_kept = |row: usize| !cut.is_some_and(|cut| cut.contains_key(&(rows.start + row)));
            let renamed: Vec<_> = (0..rows.len()).filter(|&row| is_renamed(row)).collect();
            if renamed.is_empty() {
                continue;
            }
            count += renamed.into_iter().filter(|&row| is_kept(row)).count();
            let new_column = |uuids: &Vec<Uuid>| -> Result<ArrayRef> {
                let uuids = uuids.iter().map(|uuid| self.renamed.get(uuid).unwrap_or(uuid));
                Ok(Arc::new(FixedSizeBinaryArray::try_from_iter(uuids)?))
            };
            let new = RecordBatch::try_new(schema, names.iter().map(new_column).collect::<Result<_>>()?)?;
            let edit =
                edits.get(&group).map_or(Ok(new.clone()), |changed| identities_captions::merge(changed, &new))?;
            edits.insert(group, edit);
        }
        Ok(count)
    }

    /// Reads both names back, and fails if an old one is left.
    pub fn check_renamed(&self, shards: &[Object]) -> Result<()> {
        let new: HashSet<_> = self.renamed.values().collect();
        let is_retired = |uuid: &Uuid| self.renamed.contains_key(uuid) && !new.contains(uuid);
        let check = |object: &Object| {
            let (pieces, old, _) = self.read_footer(object)?;
            let (pieces, mask) = self.read_with_names(object, pieces, &old, &[])?;
            for group in 0..old.metadata().num_row_groups() {
                let batch = read_group(&pieces, &old, &mask, group)?;
                for name in COLUMNS {
                    let left = uuids(&batch, name).into_iter().find(|uuid| is_retired(uuid));
                    ensure!(left.is_none(), "{}: its {name} still has {}", object.key, hexadecimal(&left.unwrap()));
                }
            }
            Ok(())
        };
        shards.par_iter().with_max_len(1).filter(|object| self.given_columns(&object.key).is_some()).try_for_each(check)
    }
}

#[cfg(test)]
mod tests {
    use std::fs::File;
    use std::sync::Mutex;

    use arrow::array::StringArray;
    use parquet::arrow::ArrowWriter;
    use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;

    use super::*;
    use crate::Total;
    use crate::identities_name::uuid;
    use crate::identities_store::{Store, map};

    const ENGLISH: &str = "set/v2/train/en-00000.parquet";
    const FRENCH: &str = "set/v2/train/fr-00000.parquet";

    fn name(text: &str) -> Uuid {
        uuid("text", &[text.as_bytes()])
    }

    /// One row for each text, with its item and its source.
    fn write_shard(folder: &Path, key: &str, rows: &[(&str, Uuid, Uuid)]) {
        let uuids = |uuids: Vec<Uuid>| Arc::new(FixedSizeBinaryArray::try_from_iter(uuids.iter()).unwrap()) as ArrayRef;
        let texts: Vec<_> = rows.iter().map(|(text, ..)| *text).collect();
        let batch = RecordBatch::try_from_iter([
            ("positive", Arc::new(StringArray::from(texts)) as ArrayRef),
            ("source_query", Arc::new(StringArray::from(vec!["R&amp;D"; rows.len()]))),
            ("item", uuids(rows.iter().map(|(_, item, _)| *item).collect())),
            ("source", uuids(rows.iter().map(|(.., source)| *source).collect())),
        ]);
        let batch = batch.unwrap();
        let path = folder.join("in").join(key);
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        let mut writer = ArrowWriter::try_new(File::create(&path).unwrap(), batch.schema(), None).unwrap();
        writer.write(&batch).unwrap();
        writer.close().unwrap();
    }

    fn write_english(folder: &Path) {
        let row = |text| (text, name(text), name(text));
        write_shard(folder, ENGLISH, &[row("A&amp;M"), row("plain")]);
    }

    fn write_french(folder: &Path) {
        let row = |text, english| (text, name(text), name(english));
        write_shard(folder, FRENCH, &[row("l'A et M", "A&amp;M"), row("simple", "plain")]);
    }

    fn pass(folder: &Path) -> Pass {
        Pass {
            store: Store::Folder { input: folder.join("in"), output: folder.join("out") },
            cuts: HashMap::new(),
            captions: HashMap::new(),
            additions: HashMap::new(),
            reads_references: true,
            prefixes: vec![("set/v2".into(), vec!["positive".into()])],
            renamed: Renamed::new(),
            text: None,
            state: folder.into(),
            dry_run: false,
            finished: HashMap::new(),
            journal: Mutex::new(File::create(folder.join("journal")).unwrap()),
        }
    }

    /// Finds the names in every shard, then writes those listed.
    fn run(folder: &Path, keys: &[&str]) -> Result<Vec<Total>> {
        let mut pass = pass(folder);
        let shards = pass.store.list("")?;
        pass.renamed = pass.find_renamed(&shards)?;
        let written = shards.iter().filter(|object| keys.contains(&object.key.as_str()));
        let totals = written.map(|object| Ok(pass.handle(object)?.1)).collect::<Result<_>>()?;
        pass.store = pass.store.written();
        pass.check_renamed(&pass.store.list("")?)?;
        Ok(totals)
    }

    fn read(folder: &Path, key: &str) -> RecordBatch {
        let shard = map(&folder.join("out").join(key)).unwrap();
        ParquetRecordBatchReaderBuilder::try_new(shard).unwrap().build().unwrap().next().unwrap().unwrap()
    }

    #[test]
    fn a_translation_follows_the_new_name_of_its_passage() {
        let folder = tempfile::tempdir().unwrap();
        write_english(folder.path());
        write_french(folder.path());
        let totals = run(folder.path(), &[ENGLISH, FRENCH]).unwrap();
        assert_eq!(totals.iter().map(|total| (total.references, total.names)).collect::<Vec<_>>(), [(1, 1), (0, 1)]);
        let english = read(folder.path(), ENGLISH);
        assert_eq!(english["positive"].as_string::<i32>().value(0), "A&M");
        assert_eq!(english["source_query"].as_string::<i32>().value(0), "R&amp;D");
        assert_eq!(uuids(&english, "item"), [name("A&M"), name("plain")]);
        assert_eq!(uuids(&english, "source"), [name("A&M"), name("plain")]);
        let french = read(folder.path(), FRENCH);
        assert_eq!(uuids(&french, "item"), [name("l'A et M"), name("simple")]);
        assert_eq!(uuids(&french, "source"), [name("A&M"), name("plain")]);
    }

    #[test]
    fn a_translation_without_its_passage_is_refused_before_any_write() {
        let folder = tempfile::tempdir().unwrap();
        write_french(folder.path());
        let error = run(folder.path(), &[FRENCH]).err().unwrap().to_string();
        assert!(error.contains("is no item of these shards"), "{error}");
        assert!(!folder.path().join("out").exists() && !folder.path().join("renamed.tsv").exists());
    }

    #[test]
    fn a_run_that_leaves_out_the_translations_is_refused() {
        let folder = tempfile::tempdir().unwrap();
        write_english(folder.path());
        write_french(folder.path());
        let mut pass = pass(folder.path());
        pass.prefixes = vec![("set/v2/train/en-".into(), vec!["positive".into()])];
        let error = pass.find_renamed(&pass.list_shards().unwrap()).unwrap_err().to_string();
        assert!(error.starts_with(FRENCH), "{error}");
        assert!(!folder.path().join("renamed.tsv").exists());
    }

    #[test]
    fn a_pass_that_stopped_still_knows_the_names_it_changed() {
        let folder = tempfile::tempdir().unwrap();
        write_english(folder.path());
        write_french(folder.path());
        run(folder.path(), &[ENGLISH]).unwrap();
        std::fs::copy(folder.path().join("out").join(ENGLISH), folder.path().join("in").join(ENGLISH)).unwrap();
        run(folder.path(), &[FRENCH]).unwrap();
        assert_eq!(uuids(&read(folder.path(), FRENCH), "source"), [name("A&M"), name("plain")]);
    }

    #[test]
    fn a_row_named_by_its_document_keeps_its_names() {
        let folder = tempfile::tempdir().unwrap();
        let (section, document) = (uuid("section", &[b"7"]), uuid("document", &[b"3"]));
        write_shard(folder.path(), ENGLISH, &[("A&amp;M", section, document)]);
        run(folder.path(), &[ENGLISH]).unwrap();
        let batch = read(folder.path(), ENGLISH);
        assert_eq!(batch["positive"].as_string::<i32>().value(0), "A&M");
        assert_eq!((uuids(&batch, "item"), uuids(&batch, "source")), (vec![section], vec![document]));
    }
}
