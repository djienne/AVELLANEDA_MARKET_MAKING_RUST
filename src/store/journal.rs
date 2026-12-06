//! The grid's ledger on disk: append-only JSON lines per table and UTC day while a day is
//! open, one columnar file per table and day once it is closed.
//!
//!   journal/<table>/<YYYY-MM-DD>.jsonl        open days; fsynced before every checkpoint
//!   tables/<table>/date=<YYYY-MM-DD>.parquet  closed days (DuckDB, pandas, polars)
//!
//! The checkpoint stores each open file's length. Lines beyond it were written by work the
//! checkpoint has not seen, and are cut off at the next start; the same work then writes
//! them again. So the ledger never has a fill twice, and never misses one.
use std::collections::BTreeMap;
use std::fs::{File, OpenOptions};
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use anyhow::{ensure, Context, Result};
use arrow_array::{ArrayRef, BooleanArray, Float64Array, Int64Array, RecordBatch, StringArray};
use chrono::DateTime;
use serde_json::{Map, Value};

use super::parquet;

pub struct Journal {
    dir: PathBuf,
    tables: PathBuf,
    /// Length of every journal file on disk, by `<table>/<day>.jsonl`.
    lengths: BTreeMap<String, u64>,
    /// Buffered: a line is on disk only after `sync`, which is all the checkpoint needs,
    /// and a write per line costs a round trip each on a mounted folder (40 s a market day).
    open: BTreeMap<String, BufWriter<File>>,
}

/// Entries of a directory; a directory that does not exist yet has none. Any other
/// failure is an error: a file overlooked here would later be appended to as if new.
fn entries(dir: &Path) -> Result<Vec<std::fs::DirEntry>> {
    match std::fs::read_dir(dir) {
        Ok(entries) => Ok(entries.collect::<std::io::Result<_>>().with_context(|| dir.display().to_string())?),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(Vec::new()),
        Err(error) => Err(error).with_context(|| dir.display().to_string()),
    }
}

fn date(day_ns: i64) -> String {
    DateTime::from_timestamp_nanos(day_ns).format("%Y-%m-%d").to_string()
}

/// Rows of one JSON-lines file as columns. A column is text, boolean, integer or float by
/// the values it holds; absent and null values are nulls.
pub fn columns(text: &str) -> Result<Option<RecordBatch>> {
    let rows: Vec<Map<String, Value>> = text.lines().map(serde_json::from_str).collect::<Result<_, _>>().context("journal line")?;
    let mut names: Vec<&String> = rows.iter().flat_map(Map::keys).collect();
    names.sort();
    names.dedup();
    let columns: Vec<(&String, ArrayRef)> = names.into_iter().map(|name| {
        let values = || rows.iter().map(|row| row.get(name).filter(|v| !v.is_null()));
        let array: ArrayRef = if values().flatten().any(Value::is_string) {
            Arc::new(values().map(|v| v.and_then(Value::as_str)).collect::<StringArray>())
        } else if values().flatten().any(Value::is_boolean) {
            Arc::new(values().map(|v| v.and_then(Value::as_bool)).collect::<BooleanArray>())
        } else if values().flatten().all(|v| v.is_i64()) {
            Arc::new(values().map(|v| v.and_then(Value::as_i64)).collect::<Int64Array>())
        } else {
            Arc::new(values().map(|v| v.and_then(Value::as_f64)).collect::<Float64Array>())
        };
        (name, array)
    }).collect();
    if rows.is_empty() {
        return Ok(None);
    }
    Ok(Some(RecordBatch::try_from_iter_with_nullable(columns.into_iter().map(|(name, array)| (name.as_str(), array, true)))?))
}

impl Journal {
    /// Open the journal as the checkpoint left it: files are cut back to `lengths`, and
    /// files the checkpoint does not know are removed. A checkpointed file that is gone
    /// must have its day's table: the day was then closed by work the checkpoint never saw
    /// (a crash lost the newer checkpoint but kept the unlink), and that table is the day.
    pub fn open(dir: &Path, tables: &Path, lengths: BTreeMap<String, u64>) -> Result<Self> {
        let mut kept = BTreeMap::new();
        for table in entries(dir)?.into_iter().filter(|entry| entry.path().is_dir()) {
            for file in entries(&table.path())? {
                let key = format!("{}/{}", table.file_name().to_string_lossy(), file.file_name().to_string_lossy());
                match lengths.get(&key) {
                    Some(&length) => {
                        let handle = OpenOptions::new().write(true).open(file.path())?;
                        ensure!(handle.metadata()?.len() >= length, "{key} is shorter than its checkpoint: the journal was lost");
                        handle.set_len(length)?;
                        handle.sync_all()?;
                        kept.insert(key, length);
                    }
                    None => std::fs::remove_file(file.path())?,
                }
            }
        }
        for key in lengths.keys().filter(|key| !kept.contains_key(*key)) {
            let (table, file) = key.split_once('/').context("journal key")?;
            ensure!(tables.join(table).join(format!("date={}.parquet", file.trim_end_matches(".jsonl"))).is_file(),
                    "{key} is gone and its day has no table: the journal was lost");
        }
        Ok(Self { dir: dir.into(), tables: tables.into(), lengths: kept, open: BTreeMap::new() })
    }

    pub fn append(&mut self, table: &str, day_ns: i64, line: &str) -> Result<()> {
        let key = format!("{table}/{}.jsonl", date(day_ns));
        if !self.open.contains_key(&key) {
            let path = self.dir.join(&key);
            std::fs::create_dir_all(path.parent().context("journal directory")?)?;
            let file = OpenOptions::new().create(true).append(true).open(&path).with_context(|| path.display().to_string())?;
            self.open.insert(key.clone(), BufWriter::with_capacity(1 << 20, file));
            crate::run::grid::sync_directory(&path);
        }
        let file = self.open.get_mut(&key).context("journal file")?;
        file.write_all(line.as_bytes())?;
        file.write_all(b"\n")?;
        *self.lengths.entry(key).or_insert(0) += line.len() as u64 + 1;
        Ok(())
    }

    /// Make every appended line durable; returns the lengths to store in the checkpoint.
    pub fn sync(&mut self) -> Result<BTreeMap<String, u64>> {
        for file in self.open.values_mut() {
            file.flush()?;
            file.get_ref().sync_data()?;
        }
        Ok(self.lengths.clone())
    }

    /// Turn the days before `day_ns` into tables and drop their journal files. A table is
    /// written whole, once, before its journal file goes, and never replaced: after a crash
    /// the same work may write some of the day's lines again, and they are already in it.
    pub fn close_days_before(&mut self, day_ns: i64) -> Result<()> {
        let today = date(day_ns);
        for key in self.lengths.keys().filter(|key| key.split_once('/').is_some_and(|(_, file)| file < today.as_str())).cloned().collect::<Vec<_>>() {
            if let Some(mut open) = self.open.remove(&key) {
                open.flush()?;
            }
            let (path, (table, file)) = (self.dir.join(&key), key.split_once('/').context("journal key")?);
            let target = self.tables.join(table).join(format!("date={}.parquet", file.trim_end_matches(".jsonl")));
            if let Some(batch) = columns(&std::fs::read_to_string(&path)?)?.filter(|_| !target.is_file()) {
                let delta: Vec<&str> = batch.schema_ref().fields().iter().map(|f| f.name().as_str()).filter(|name| name.ends_with("_ns")).collect();
                std::fs::create_dir_all(target.parent().context("table directory")?)?;
                parquet::write(&target, &batch, &delta, &[])?;
            }
            std::fs::remove_file(&path)?;
            self.lengths.remove(&key);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::time::DAY;
    use arrow_array::Array;

    /// A restart resumes at the checkpoint: later lines vanish, closed days become tables
    /// whose columns keep their types and nulls.
    #[test]
    fn journal_rolls_back_to_the_checkpoint_and_closes_days() {
        let root = std::env::temp_dir().join(format!("avmm-journal-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let (dir, tables) = (root.join("journal"), root.join("tables"));
        let mut journal = Journal::open(&dir, &tables, BTreeMap::new()).unwrap();
        journal.append("fills", 0, r#"{"coin":"MNT","time_ns":5,"price":1.5,"maker":true}"#).unwrap();
        let checkpoint = journal.sync().unwrap();
        journal.append("fills", 0, r#"{"coin":"MNT","time_ns":7,"price":2,"maker":false}"#).unwrap();
        journal.append("fills", DAY, r#"{"coin":"MNT","time_ns":9}"#).unwrap();
        journal.sync().unwrap();
        drop(journal);

        let mut journal = Journal::open(&dir, &tables, checkpoint).unwrap();
        assert_eq!(std::fs::read_to_string(dir.join("fills/1970-01-01.jsonl")).unwrap().lines().count(), 1);
        assert!(!dir.join("fills/1970-01-02.jsonl").exists(), "a file the checkpoint never saw is dropped");
        journal.append("fills", 0, r#"{"coin":"MNT","time_ns":8,"price":null,"maker":false}"#).unwrap();
        journal.sync().unwrap();
        journal.close_days_before(DAY).unwrap();
        assert!(!dir.join("fills/1970-01-01.jsonl").exists());
        // A crash kept that unlink but lost the checkpoint after it: the old checkpoint
        // names a file that is gone. Redoing the tail must not replace the whole table.
        let mut redo = Journal::open(&dir, &tables, BTreeMap::from([("fills/1970-01-01.jsonl".to_string(), 52)])).unwrap();
        redo.append("fills", 0, r#"{"coin":"MNT","time_ns":8}"#).unwrap();
        let tail = redo.sync().unwrap();
        // ... also when a second crash comes after the tail was checkpointed, before the day was closed again.
        drop(redo);
        let mut redo = Journal::open(&dir, &tables, tail).unwrap();
        redo.close_days_before(DAY).unwrap();
        assert!(!dir.join("fills/1970-01-01.jsonl").exists());
        assert!(Journal::open(&dir, &tables, BTreeMap::from([("fills/1970-01-03.jsonl".to_string(), 9)])).is_err(), "gone, and no table");
        let (batches, _) = parquet::read(&tables.join("fills/date=1970-01-01.parquet")).unwrap();
        let batch = &batches[0];
        assert_eq!(batch.schema().fields().iter().map(|f| format!("{}:{}", f.name(), f.data_type())).collect::<Vec<_>>(),
                   ["coin:Utf8", "maker:Boolean", "price:Float64", "time_ns:Int64"]);
        let times = batch.column(3).as_any().downcast_ref::<Int64Array>().unwrap();
        let prices = batch.column(2).as_any().downcast_ref::<Float64Array>().unwrap();
        assert_eq!((times.values().to_vec(), prices.value(0), prices.is_null(1)), (vec![5, 8], 1.5, true));
        std::fs::remove_dir_all(&root).unwrap();
    }
}
