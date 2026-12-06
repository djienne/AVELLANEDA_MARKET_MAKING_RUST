//! Parquet tables: typed columns, zstd level 3 (most of the ratio, still fast to decode),
//! delta-encoded timestamps, row-group statistics. Files appear atomically, so a reader
//! never sees a partial one. Readable directly from DuckDB, pandas or polars.
use std::collections::HashMap;
use std::fs::File;
use std::io::Write;
use std::path::Path;

use anyhow::{ensure, Context, Result};
use arrow_array::RecordBatch;
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
use parquet::arrow::ArrowWriter;
use parquet::basic::{Compression, Encoding, ZstdLevel};
use parquet::file::metadata::KeyValue;
use parquet::file::properties::WriterProperties;
use parquet::schema::types::ColumnPath;

/// Write one table. `delta` names the monotone integer columns (timestamps); `notes` are
/// file-level key/value facts about the table.
pub fn write(path: &Path, batch: &RecordBatch, delta: &[&str], notes: &[(&str, String)]) -> Result<()> {
    let mut properties = WriterProperties::builder()
        .set_compression(Compression::ZSTD(ZstdLevel::try_new(3)?))
        .set_max_row_group_row_count(Some(131_072))
        .set_key_value_metadata(Some(notes.iter().map(|(k, v)| KeyValue::new((*k).to_string(), v.clone())).collect()));
    for column in delta {
        let column = ColumnPath::from(*column);
        properties = properties.set_column_dictionary_enabled(column.clone(), false)
            .set_column_encoding(column, Encoding::DELTA_BINARY_PACKED);
    }
    std::fs::create_dir_all(path.parent().context("table directory")?)?;
    let partial = path.with_extension("tmp");
    // Encoded in memory, written and read in one piece: the data folders are mounted from
    // Windows, where every small read or write is a round trip.
    let mut writer = ArrowWriter::try_new(Vec::new(), batch.schema(), Some(properties.build()))?;
    writer.write(batch)?;
    let mut file = File::create(&partial)?;
    file.write_all(&writer.into_inner()?)?;
    file.sync_all()?;
    drop(file); // closed before the rename: on the mount a file renamed while open is then not found under its new name
    std::fs::rename(&partial, path)?;
    // The Docker Desktop bind mount once reported a just-renamed file as missing.
    ensure!(path.is_file(), "{} missing after rename", path.display());
    Ok(())
}

/// All batches of a table and its file-level notes.
pub fn read(path: &Path) -> Result<(Vec<RecordBatch>, HashMap<String, String>)> {
    let builder = ParquetRecordBatchReaderBuilder::try_new(bytes::Bytes::from(std::fs::read(path)?))?;
    let notes = builder.metadata().file_metadata().key_value_metadata().into_iter().flatten()
        .filter_map(|kv| Some((kv.key.clone(), kv.value.clone()?))).collect();
    let batches = builder.build()?.collect::<std::result::Result<Vec<_>, _>>()?;
    Ok((batches, notes))
}
