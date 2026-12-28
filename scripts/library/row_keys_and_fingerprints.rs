//! Training rows as the lists name them: by key and by fingerprint.
//!
//! File: scripts/library/row_keys_and_fingerprints.rs
//! Author: Ash Vardanian
//! Date: December 27, 2026

use std::collections::HashMap;
use std::fmt::Write;
use std::fs::File;
use std::path::Path;

use anyhow::{Result, bail};
use arrow::array::{Array, AsArray, BooleanArray};
use arrow::compute::cast;
use arrow::datatypes::{DataType, Float64Type, Schema};
use arrow::util::display::array_value_to_string;
use parquet::arrow::ProjectionMask;
use parquet::arrow::arrow_reader::{ParquetRecordBatchReaderBuilder, RowSelection};
use parquet::file::reader::ChunkReader;
use parquet::schema::types::SchemaDescriptor;
use stringzilla::Sha256;
use unicode_properties::{GeneralCategory, GeneralCategoryGroup, UnicodeGeneralCategory};

/// How a row is named in the lists.
pub struct RowName {
    pub key: String,
    pub fingerprint: String,
}

fn holds_binary(kind: &DataType) -> bool {
    match kind {
        DataType::Struct(fields) => fields.iter().any(|field| holds_binary(field.data_type())),
        DataType::List(field) | DataType::LargeList(field) => holds_binary(field.data_type()),
        kind => kind.is_binary(),
    }
}

/// The columns that a fingerprint covers.
pub fn printed_columns(schema: &Schema, parquet: &SchemaDescriptor) -> ProjectionMask {
    let roots = (0..schema.fields().len()).filter(|&at| !holds_binary(schema.field(at).data_type()));
    ProjectionMask::roots(parquet, roots)
}

/// The string as Python's `repr` prints it.
fn write_text(text: &str, out: &mut String) {
    let quote = if text.contains('\'') && !text.contains('"') { '"' } else { '\'' };
    out.push(quote);
    for character in text.chars() {
        let is_hidden = match character.general_category_group() {
            GeneralCategoryGroup::Other => true,
            GeneralCategoryGroup::Separator => {
                character.general_category() != GeneralCategory::SpaceSeparator || character != ' '
            }
            _ => false,
        };
        match character {
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\\' => out.push_str("\\\\"),
            _ if character == quote => out.extend(['\\', quote]),
            _ if !is_hidden => out.push(character),
            '\0'..='\u{ff}' => write!(out, "\\x{:02x}", character as u32).unwrap(),
            '\u{100}'..='\u{ffff}' => write!(out, "\\u{:04x}", character as u32).unwrap(),
            _ => write!(out, "\\U{:08x}", character as u32).unwrap(),
        }
    }
    out.push(quote);
}

/// The number as Python's `repr` prints it: the fewest digits that name it, and the even one of two
/// that are as near.
pub fn write_float(value: f64, out: &mut String) {
    if !value.is_finite() {
        out.push_str(&value.to_string().to_lowercase());
        return;
    }
    // The shortest form rounds a tie up, and the form of a given length rounds it to even.
    let shortest = format!("{value:e}");
    let (digits, exponent) = shortest.split_once('e').unwrap();
    let (decimals, exponent) =
        (digits.trim_start_matches('-').len().saturating_sub(2), exponent.parse::<i32>().unwrap());
    let rounded = format!("{value:.decimals$e}");
    let is_same = rounded.parse() == Ok(value);
    if value != 0.0 && !(-4..16).contains(&exponent) {
        let digits = if is_same { rounded.split_once('e').unwrap().0 } else { digits };
        write!(out, "{digits}e{exponent:+03}").unwrap();
    } else if is_same {
        write!(out, "{value:.*}", (decimals as i32 - exponent).max(1) as usize).unwrap();
    } else {
        write!(out, "{value:?}").unwrap();
    }
}

/// The value as Python's `repr` prints it.
fn write_value(array: &dyn Array, row: usize, out: &mut String) -> Result<()> {
    if array.is_null(row) {
        out.push_str("None");
        return Ok(());
    }
    match array.data_type() {
        DataType::Utf8 | DataType::LargeUtf8 | DataType::Utf8View | DataType::Dictionary(..) => {
            write_text(&array_value_to_string(array, row)?, out)
        }
        kind if kind.is_integer() => out.push_str(&array_value_to_string(array, row)?),
        kind if kind.is_floating() => {
            let value = cast(&array.slice(row, 1), &DataType::Float64)?.as_primitive::<Float64Type>().value(0);
            write_float(value, out);
        }
        DataType::Boolean => {
            let value = array.as_any().downcast_ref::<BooleanArray>().unwrap().value(row);
            out.push_str(if value { "True" } else { "False" });
        }
        DataType::List(_) | DataType::LargeList(_) => {
            let values = match array.as_list_opt::<i32>() {
                Some(lists) => lists.value(row),
                None => array.as_list::<i64>().value(row),
            };
            out.push('[');
            for at in 0..values.len() {
                out.push_str(if at == 0 { "" } else { ", " });
                write_value(&values, at, out)?;
            }
            out.push(']');
        }
        DataType::Struct(fields) => {
            out.push('{');
            for (order, (field, values)) in fields.iter().zip(array.as_struct().columns()).enumerate() {
                out.push_str(if order == 0 { "" } else { ", " });
                write_text(field.name(), out);
                out.push_str(": ");
                write_value(values, row, out)?;
            }
            out.push('}');
        }
        kind => bail!("no fingerprint for a column of {kind}"),
    }
    Ok(())
}

/// The names of the given rows, in order, of the shard.
///
/// The fingerprint is the start of the SHA-256 of what Python prints for `sorted(row.items())`
/// without binary columns, so it equals the ones in the lists made before.
pub fn name_rows(path: &Path, rows: &[usize]) -> Result<HashMap<usize, RowName>> {
    name_rows_of(ParquetRecordBatchReaderBuilder::try_new(File::open(path)?)?, rows)
}

/// The same for an open shard. It reads the `printed_columns` of the row groups that hold a row.
pub fn name_rows_of<T: ChunkReader + 'static>(
    builder: ParquetRecordBatchReaderBuilder<T>,
    rows: &[usize],
) -> Result<HashMap<usize, RowName>> {
    let schema = builder.schema().clone();
    let mask = printed_columns(&schema, builder.parquet_schema());
    let (mut groups, mut ranges, mut start, mut before) = (Vec::new(), Vec::new(), 0, 0);
    for (group, metadata) in builder.metadata().row_groups().iter().enumerate() {
        let end = start + metadata.num_rows() as usize;
        let here = rows.partition_point(|&row| row < start)..rows.partition_point(|&row| row < end);
        if !here.is_empty() {
            groups.push(group);
            ranges.extend(rows[here].iter().map(|row| row - start + before).map(|at| at..at + 1));
            before += end - start;
        }
        start = end;
    }
    let selection = RowSelection::from_consecutive_ranges(ranges.into_iter(), before);
    let mut names = HashMap::with_capacity(rows.len());
    let mut places = rows.iter();
    for batch in builder.with_projection(mask).with_row_groups(groups).with_row_selection(selection).build()? {
        let batch = batch?;
        let schema = batch.schema();
        let mut columns: Vec<_> = schema.fields().iter().map(|field| field.name()).zip(batch.columns()).collect();
        columns.sort_by_key(|(name, _)| *name);
        for at in 0..batch.num_rows() {
            let row = *places.next().unwrap();
            let mut printed = String::from("[");
            for (order, (name, column)) in columns.iter().enumerate() {
                printed.push_str(if order == 0 { "(" } else { ", (" });
                write_text(name, &mut printed);
                printed.push_str(", ");
                write_value(column, at, &mut printed)?;
                printed.push(')');
            }
            printed.push(']');
            let digest = Sha256::hash(printed.as_bytes());
            let fingerprint = digest[..8].iter().map(|byte| format!("{byte:02x}")).collect();
            let key = match batch.column_by_name("key") {
                Some(keys) if keys.is_valid(at) => array_value_to_string(keys, at)?,
                _ => String::new(),
            };
            names.insert(row, RowName { key: if key.is_empty() { format!("row {row}") } else { key }, fingerprint });
        }
    }
    Ok(names)
}

/// Quoted as the lists made before are: only where a tab, a quote or a line break needs it.
pub fn write_line(fields: &[&str], out: &mut String) {
    for (at, field) in fields.iter().enumerate() {
        out.push_str(if at == 0 { "" } else { "\t" });
        if field.contains(['\t', '"', '\n', '\r']) {
            out.extend(["\"", &field.replace('"', "\"\""), "\""]);
        } else {
            out.push_str(field);
        }
    }
    out.push('\n');
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn numbers_print_as_in_python() {
        let mut out = String::new();
        // The second is as near to ...813.
        for value in
            [2.092123031616211e-5, 0.0013246536254882812, 0.0001, 1.0, 0.0, -3e-7, 1e16, 123456789012345.6, f64::NAN]
        {
            write_float(value, &mut out);
            out.push(' ');
        }
        assert_eq!(
            out,
            "2.092123031616211e-05 0.0013246536254882812 0.0001 1.0 0.0 -3e-07 1e+16 123456789012345.6 nan "
        );
    }

    #[test]
    fn text_prints_as_in_python() {
        let mut out = String::new();
        write_text("it's \u{a0}กำ\u{200b}\n\\", &mut out);
        write_text("'\"", &mut out);
        assert_eq!(out, "\"it's \\xa0กำ\\u200b\\n\\\\\"'\\'\"'");
    }
}
