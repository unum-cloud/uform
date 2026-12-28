//! Writes new translations into the caption lists of rows that stay, each in place of the older
//! ones in its language.
//!
//! File: scripts/tools/identities_additions.rs
//! Author: Ash Vardanian
//! Date: December 28, 2026

use std::collections::{BTreeMap, HashMap};
use std::fs::File;
use std::ops::AddAssign;
use std::path::{Path, PathBuf};
use std::sync::{Arc, LazyLock};

use anyhow::{Context, Result, ensure};
use arrow::array::{Array, ArrayRef, AsArray, ListArray, ListBuilder, RecordBatch, StringArray, StringBuilder};
use arrow::compute::cast;
use arrow::datatypes::{DataType, Field, Int64Type, Schema};
use corpus_tools::character_references;
use corpus_tools::rows::write_line;
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
use rayon::prelude::*;
use regex::Regex;

/// The translator whose texts are added, then those whose texts they replace besides its own.
pub const TRANSLATORS: [&str; 3] = ["translategemma27b", "translategemma12b", "nllb3b"];

/// The new texts of one row, by their languages.
#[derive(Default)]
pub struct Added {
    pub key: String,
    pub fingerprint: String,
    pub texts: BTreeMap<String, String>,
}

/// The texts to add to each shard, by their rows.
pub type Additions = HashMap<String, BTreeMap<usize, Added>>;

/// A text that is not written, and why.
pub struct Refused {
    pub shard: String,
    pub row: usize,
    pub language: String,
    pub reason: &'static str,
    pub text: String,
}

#[derive(Clone, Copy, Default)]
pub struct Counts {
    pub rows: usize,
    pub texts: usize,
    /// Texts in a language that their row lacked.
    pub new_languages: usize,
    /// Captions that made way, by `TRANSLATORS`.
    pub replaced: [usize; 3],
    /// Shards that had no columns of the translator.
    pub gained: usize,
}

impl AddAssign for Counts {
    fn add_assign(&mut self, more: Self) {
        self.rows += more.rows;
        self.texts += more.texts;
        self.new_languages += more.new_languages;
        self.replaced.iter_mut().zip(more.replaced).for_each(|(count, more)| *count += more);
        self.gained += more.gained;
    }
}

pub fn columns(translator: &str) -> [String; 2] {
    ["captions", "languages"].map(|kind| format!("{translator}_{kind}"))
}

/// A list of texts, as every shard with translations has it.
pub fn list_field(name: &str) -> Field {
    Field::new_list(name, Field::new("element", DataType::Utf8, true), true)
}

pub fn read_additions(lists: &[PathBuf]) -> Result<Additions> {
    let mut additions = Additions::new();
    for list in lists {
        for batch in ParquetRecordBatchReaderBuilder::try_new(File::open(list)?)?.build()? {
            let batch = batch?;
            let column = |name: &str, kind: DataType| -> Result<ArrayRef> {
                let column = batch.column_by_name(name);
                let column = column.with_context(|| format!("{} has no column {name}", list.display()))?;
                ensure!(column.null_count() == 0, "{} has a row without {name}", list.display());
                Ok(cast(column, &kind)?)
            };
            let names = ["shard", "key", "row_sha256", "model", "language", "text"];
            let texts = names.iter().map(|name| column(name, DataType::Utf8)).collect::<Result<Vec<_>>>()?;
            let rows = column("row", DataType::Int64)?;
            for (at, &row) in rows.as_primitive::<Int64Type>().values().iter().enumerate() {
                let [shard, key, fingerprint, model, language, text] =
                    std::array::from_fn(|column| texts[column].as_string::<i32>().value(at));
                ensure!(model == TRANSLATORS[0], "{} adds texts of {model}, not {}", list.display(), TRANSLATORS[0]);
                let row = usize::try_from(row).with_context(|| format!("{}: row {row}", list.display()))?;
                if !additions.contains_key(shard) {
                    additions.insert(shard.into(), BTreeMap::new());
                }
                let added = additions.get_mut(shard).unwrap().entry(row).or_default();
                if added.texts.is_empty() {
                    (added.key, added.fingerprint) = (key.into(), fingerprint.into());
                }
                let is_same = added.key == key && added.fingerprint == fingerprint;
                ensure!(is_same, "row {row} of {shard} has two keys or fingerprints");
                let old = added.texts.insert(language.into(), text.into());
                ensure!(old.is_none(), "row {row} of {shard} has two texts in {language}");
            }
        }
    }
    Ok(additions)
}

/// Whether most letters of a text belong to the language's script, and none to a neighbour's
/// alphabet, by the rule that the translations were made with.
fn is_in_script(text: &str, language: &str) -> bool {
    static LETTERS: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"\p{L}").unwrap());
    static KANA: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"[\p{Hiragana}\p{Katakana}ー&&\p{L}]").unwrap());
    static SCRIPTS: LazyLock<HashMap<&str, Regex>> = LazyLock::new(|| {
        let scripts = [
            ("ru uk", r"\p{Cyrillic}"),
            ("ar fa", r"\p{Arabic}\u{640}"),
            ("bn", r"\p{Bengali}"),
            ("el", r"\p{Greek}"),
            ("he", r"\p{Hebrew}"),
            ("hi", r"\p{Devanagari}"),
            ("ja", r"\p{Han}\p{Hiragana}\p{Katakana}ー"),
            ("ko", r"\p{Hangul}"),
            ("te", r"\p{Telugu}"),
            ("th", r"\p{Thai}"),
            ("zh", r"\p{Han}"),
            ("", r"\p{Latin}"),
        ];
        let compile = |(languages, script): (&'static str, &str)| {
            let letters = Regex::new(&format!(r"[{script}&&\p{{L}}]")).unwrap();
            languages.split(' ').map(move |language| (language, letters.clone()))
        };
        scripts.into_iter().flat_map(compile).collect()
    });
    let neighbours = match language {
        "uk" => "ыэъёЫЭЪЁ",
        "ru" => "іїєґІЇЄҐ",
        "ar" => "پچژ",
        _ => "",
    };
    let letters = LETTERS.find_iter(text).count();
    if letters == 0 || text.contains(|letter| neighbours.contains(letter)) {
        return false;
    }
    let kana = KANA.is_match(text);
    if language == "zh" && kana || language == "ja" && letters >= 12 && !kana {
        return false;
    }
    let script = SCRIPTS.get(language).unwrap_or(&SCRIPTS[""]);
    2 * script.find_iter(text).count() >= letters
}

fn fault(text: &str, language: &str) -> Option<&'static str> {
    if !is_in_script(text, language) {
        return Some("script");
    }
    character_references::read(text).map(|_| "reference")
}

/// Takes out the texts that cannot stand in a corpus, so that their rows keep what they have.
pub fn refuse(additions: &mut Additions) -> Vec<Refused> {
    let refuse_in = |(shard, rows): (&String, &mut BTreeMap<usize, Added>)| {
        let mut refused = Vec::new();
        for (&row, added) in rows.iter_mut() {
            added.texts.retain(|language, text| {
                let Some(reason) = fault(text, language) else { return true };
                let (shard, language, text) = (shard.clone(), language.clone(), std::mem::take(text));
                refused.push(Refused { shard, row, language, reason, text });
                false
            });
        }
        rows.retain(|_, added| !added.texts.is_empty());
        refused
    };
    let mut refused: Vec<_> = additions.par_iter_mut().flat_map_iter(refuse_in).collect();
    additions.retain(|_, rows| !rows.is_empty());
    refused.sort_by(|one, other| (&one.shard, one.row, &one.language).cmp(&(&other.shard, other.row, &other.language)));
    refused
}

pub fn write_refused(refused: &[Refused], path: &Path) -> Result<()> {
    let mut lines = String::from("shard\trow\tlanguage\treason\ttext\n");
    for Refused { shard, row, language, reason, text } in refused {
        write_line(&[shard, &row.to_string(), language, reason, text], &mut lines);
    }
    Ok(std::fs::write(path, lines)?)
}

/// The changed columns of the batch, whose first row is the shard's row `first`.
///
/// A batch without the translator's columns gets them, with an empty list in each row that gets no
/// text.
pub fn add(batch: &RecordBatch, first: usize, added: &BTreeMap<usize, Added>) -> Result<(RecordBatch, Counts)> {
    let mut counts = Counts::default();
    let wanted = |row: usize| added.get(&(first + row)).map(|added| &added.texts);
    for texts in (0..batch.num_rows()).filter_map(wanted) {
        counts.rows += 1;
        counts.texts += texts.len();
        counts.new_languages += texts.len();
    }
    // Languages that a row had, however many translators and captions it had them from
    let mut had = vec![Vec::new(); batch.num_rows()];
    let mut changed = Vec::new();
    for (order, translator) in TRANSLATORS.into_iter().enumerate() {
        let names = columns(translator);
        let lists: Vec<_> = names.iter().filter_map(|name| batch.column_by_name(name)).collect();
        ensure!(lists.len() != 1, "it has one of the columns {} and {}", names[0], names[1]);
        if lists.is_empty() && order > 0 {
            continue;
        }
        let lists = lists.into_iter().zip(&names).map(|(list, name)| {
            let list = list.as_list_opt::<i32>().filter(|list| list.value_type() == DataType::Utf8);
            list.with_context(|| format!("its column {name} lists no text"))
        });
        let lists: Vec<&ListArray> = lists.collect::<Result<_>>()?;
        let fields = names
            .each_ref()
            .map(|name| batch.schema().field_with_name(name).cloned().unwrap_or_else(|_| list_field(name)));
        let mut new = fields.each_ref().map(|field| {
            let DataType::List(element) = field.data_type() else { unreachable!("checked above") };
            ListBuilder::new(StringBuilder::new()).with_field(element.clone())
        });
        let mut replaced = 0;
        for (row, had) in had.iter_mut().enumerate() {
            let wanted = wanted(row);
            let values: Vec<ArrayRef> = lists.iter().map(|list| list.value(row)).collect();
            if let [texts, languages] = &values[..] {
                let (texts, languages): (&StringArray, &StringArray) = (texts.as_string(), languages.as_string());
                ensure!(
                    texts.len() == languages.len(),
                    "the {translator} captions of row {} do not match their languages",
                    first + row
                );
                for (text, language) in texts.iter().zip(languages) {
                    if let Some(language) = language.filter(|&name| wanted.is_some_and(|new| new.contains_key(name))) {
                        replaced += 1;
                        if !had.iter().any(|known| known == language) {
                            had.push(language.to_string());
                        }
                        continue;
                    }
                    new[0].values().append_option(text);
                    new[1].values().append_option(language);
                }
            }
            let gains = wanted.filter(|_| order == 0);
            for (language, text) in gains.into_iter().flatten() {
                new[0].values().append_value(text);
                new[1].values().append_value(language);
            }
            for (at, new) in new.iter_mut().enumerate() {
                new.append(gains.is_some() || lists.get(at).is_none_or(|list| list.is_valid(row)));
            }
        }
        counts.replaced[order] = replaced;
        if replaced == 0 && order > 0 {
            continue;
        }
        for (field, mut new) in fields.into_iter().zip(new) {
            changed.push((field, Arc::new(new.finish()) as ArrayRef));
        }
    }
    counts.new_languages -= had.iter().map(Vec::len).sum::<usize>();
    let (fields, columns): (Vec<_>, _) = changed.into_iter().unzip();
    Ok((RecordBatch::try_new(Arc::new(Schema::new(fields)), columns)?, counts))
}

#[cfg(test)]
mod tests {
    use std::sync::Mutex;

    use arrow::array::{FixedSizeBinaryArray, Int64Array};
    use arrow::compute::concat_batches;
    use corpus_tools::rows::name_rows;
    use parquet::arrow::ArrowWriter;

    use super::*;
    use crate::Pass;
    use crate::identities_captions::{Caption, Captions, Listed};
    use crate::identities_store::{self, Store};

    const KEY: &str = "set/v1/train/all-00000.parquet";

    /// Captions such as `old de`, one for each language of a row.
    fn lists(rows: [&str; 3], prefix: &str) -> ArrayRef {
        let element = Field::new("element", DataType::Utf8, true);
        let mut lists = ListBuilder::new(StringBuilder::new()).with_field(element);
        for row in rows {
            lists.append_value(row.split_whitespace().map(|language| Some(format!("{prefix}{language}"))));
        }
        Arc::new(lists.finish())
    }

    fn write(path: &Path, batch: &RecordBatch) {
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        let mut writer = ArrowWriter::try_new(File::create(path).unwrap(), batch.schema(), None).unwrap();
        for start in (0..batch.num_rows()).step_by(2) {
            writer.write(&batch.slice(start, 2.min(batch.num_rows() - start))).unwrap();
            writer.flush().unwrap();
        }
        writer.close().unwrap();
    }

    /// Row groups of two rows and of one, with the languages of each row by each translator.
    fn write_shard(folder: &Path, translators: &[(&str, [&str; 3])]) -> RecordBatch {
        let uuids = |rows: [[u8; 16]; 3]| Arc::new(FixedSizeBinaryArray::try_from_iter(rows.iter()).unwrap());
        let mut columns: Vec<(String, ArrayRef)> = vec![
            ("key".into(), Arc::new(StringArray::from(vec!["a", "b", "c"]))),
            ("item".into(), uuids([[1; 16], [2; 16], [3; 16]])),
            ("source".into(), uuids([[4; 16], [5; 16], [6; 16]])),
        ];
        for (translator, rows) in translators {
            let [captions, languages] = super::columns(translator);
            columns.extend([(captions, lists(*rows, "old ")), (languages, lists(*rows, ""))]);
        }
        let batch = RecordBatch::try_from_iter(columns).unwrap();
        write(&folder.join("in").join(KEY), &batch);
        batch
    }

    fn list(folder: &Path, texts: &[(usize, &str, &str)]) -> Additions {
        let names = name_rows(&folder.join("in").join(KEY), &[0, 1, 2]).unwrap();
        let mut rows = BTreeMap::<usize, Added>::new();
        for &(row, language, text) in texts {
            let added = rows.entry(row).or_default();
            (added.key, added.fingerprint) = (names[&row].key.clone(), names[&row].fingerprint.clone());
            added.texts.insert(language.into(), text.into());
        }
        HashMap::from([(KEY.into(), rows)])
    }

    fn run(folder: &Path, captions: Captions, additions: Additions) -> Result<(RecordBatch, Counts)> {
        let store = Store::Folder { input: folder.join("in"), output: folder.join("out") };
        let object = store.find(KEY)?.unwrap();
        let pass = Pass {
            store,
            cuts: HashMap::new(),
            captions,
            additions,
            reads_references: false,
            prefixes: Vec::new(),
            renamed: HashMap::new(),
            text: None,
            state: folder.into(),
            dry_run: false,
            finished: HashMap::new(),
            journal: Mutex::new(File::create(folder.join("journal"))?),
        };
        let (_, total) = pass.handle(&object)?;
        let shard = ParquetRecordBatchReaderBuilder::try_new(identities_store::map(&folder.join("out").join(KEY))?)?;
        assert_eq!(shard.metadata().num_row_groups(), 2);
        let schema = shard.schema().clone();
        let batches: Vec<_> = shard.build()?.collect::<Result<_, _>>()?;
        Ok((concat_batches(&schema, &batches)?, total.added))
    }

    #[test]
    fn a_new_text_replaces_its_language_from_every_translator() {
        let folder = tempfile::tempdir().unwrap();
        let [large, medium, small] = TRANSLATORS;
        let old = write_shard(
            folder.path(),
            &[(large, ["fr", "de", "fr"]), (medium, ["de es", "de", "de"]), (small, ["de mi", "", "de"])],
        );
        let additions = list(folder.path(), &[(0, "de", "neu"), (0, "hi", "नया")]);
        // The same write removes a caption of the row that gets others
        let mut removed = Listed { fingerprint: additions[KEY][&0].fingerprint.clone(), ..Default::default() };
        removed.captions.insert(Caption { model: medium.into(), language: "es".into(), text: "old es".into() });
        let captions = HashMap::from([(KEY.into(), BTreeMap::from([(0, removed)]))]);
        let (new, counts) = run(folder.path(), captions, additions).unwrap();

        assert_eq!((counts.rows, counts.texts, counts.new_languages, counts.replaced), (1, 2, 1, [0, 1, 1]));
        assert_eq!(&new["translategemma27b_languages"], &lists(["fr de hi", "de", "fr"], ""));
        assert_eq!(new["translategemma27b_captions"].as_list::<i32>().value(0).as_string::<i32>().value(1), "neu");
        assert_eq!(&new["translategemma12b_languages"], &lists(["", "de", "de"], ""));
        assert_eq!(&new["nllb3b_captions"], &lists(["mi", "", "de"], "old "));
        assert_eq!(new.schema(), old.schema());
        for name in ["key", "item", "source"] {
            assert_eq!(&new[name], &old[name], "{name}");
        }
    }

    #[test]
    fn a_shard_without_the_translator_gains_its_columns() {
        let folder = tempfile::tempdir().unwrap();
        let old = write_shard(folder.path(), &[(TRANSLATORS[2], ["de", "", "mi"])]);
        let (new, counts) = run(folder.path(), HashMap::new(), list(folder.path(), &[(0, "de", "de")])).unwrap();
        assert_eq!((counts.gained, counts.replaced), (1, [0, 0, 1]));
        assert_eq!(new.num_columns(), old.num_columns() + 2);
        for name in columns(TRANSLATORS[0]) {
            assert_eq!(&new[name.as_str()], &lists(["de", "", ""], ""));
            assert_eq!(new[name.as_str()].null_count(), 0);
        }
        assert_eq!(&new["nllb3b_languages"], &lists(["", "", "mi"], ""));
        assert_eq!(&new["item"], &old["item"]);
    }

    #[test]
    fn a_shard_with_another_key_or_fingerprint_is_left_alone() {
        let folder = tempfile::tempdir().unwrap();
        write_shard(folder.path(), &[(TRANSLATORS[0], ["fr", "", ""])]);
        for change in [|added: &mut Added| added.key = "z".into(), |added: &mut Added| added.fingerprint = "0".into()] {
            let mut additions = list(folder.path(), &[(2, "de", "neu")]);
            change(additions.get_mut(KEY).unwrap().get_mut(&2).unwrap());
            let error = run(folder.path(), HashMap::new(), additions).err().unwrap().to_string();
            assert!(error.contains("in the list"), "{error}");
            assert!(!folder.path().join("out").exists());
        }
    }

    #[test]
    fn a_text_in_another_script_or_with_a_reference_is_refused() {
        let folder = tempfile::tempdir().unwrap();
        write_shard(folder.path(), &[(TRANSLATORS[0], ["", "", ""])]);
        let texts = [
            (0, "ru", "Кот и пёс"),
            (0, "uk", "Кот и пёс"),
            (0, "ja", "データ"),
            (0, "fr", "L&#39;eau"),
            (0, "hi", "A cat"),
            (1, "zh", "ひらがな"),
            (1, "sw", "1984"),
        ];
        let mut additions = list(folder.path(), &texts);
        let refused = refuse(&mut additions);
        let reasons: Vec<_> = refused.iter().map(|text| (text.row, text.language.as_str(), text.reason)).collect();
        let script = "script";
        assert_eq!(
            reasons,
            [(0, "fr", "reference"), (0, "hi", script), (0, "uk", script), (1, "sw", script), (1, "zh", script)]
        );
        assert!(additions[KEY][&0].texts.keys().eq(["ja", "ru"]));
        assert!(!additions[KEY].contains_key(&1));
    }

    #[test]
    fn a_list_with_one_language_twice_for_a_row_is_refused() {
        let folder = tempfile::tempdir().unwrap();
        let path = folder.path().join("list.parquet");
        let same = |text: &str| Arc::new(StringArray::from(vec![text; 2])) as ArrayRef;
        let mut columns = vec![("row", Arc::new(Int64Array::from(vec![7, 7])) as ArrayRef)];
        columns.extend([("shard", same(KEY)), ("key", same("a")), ("row_sha256", same("0"))]);
        columns.extend([("model", same(TRANSLATORS[0])), ("language", same("de"))]);
        columns.push(("text", Arc::new(StringArray::from(vec!["eins", "zwei"]))));
        write(&path, &RecordBatch::try_from_iter(columns).unwrap());
        let error = read_additions(&[path]).err().unwrap().to_string();
        assert!(error.contains("two texts in de"), "{error}");
    }
}
