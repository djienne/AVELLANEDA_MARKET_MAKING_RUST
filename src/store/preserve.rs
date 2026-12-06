//! Keep a short list of coins' archive partitions beyond the hub's 90-day retention.
//!
//! A byte copy in the hub's own layout, so the reader takes it as a second root. Only the
//! streams the reader uses are kept, and only hours that ended a while ago.
use std::path::Path;

use anyhow::{ensure, Context, Result};
use chrono::NaiveDate;

use crate::data::hub::coin_key;
use crate::time::HOUR;

const STREAMS: [&str; 5] = ["l2_fast", "trades", "activeAssetCtx", "funding", "metadata"];

fn entries(directory: &Path) -> Vec<std::path::PathBuf> {
    std::fs::read_dir(directory).into_iter().flatten().flatten().map(|entry| entry.path()).collect()
}

/// Mirror every hour of `coins` that ended before `before_ns` from `source` to `target`.
/// An hour is mirrored, not merged: when the hub compacts it later, the parts copied
/// earlier go. Hours the hub has already deleted are left alone. Returns files and bytes copied.
pub fn preserve(source: &Path, target: &Path, coins: &[String], before_ns: i64) -> Result<(usize, u64)> {
    let (mut files, mut bytes) = (0, 0);
    for coin in coins {
        for stream in STREAMS {
            let relative = Path::new("events").join(coin_key(coin)).join(stream);
            for date_dir in entries(&source.join(&relative)) {
                let Some(day) = date_dir.file_name().and_then(|n| NaiveDate::parse_from_str(n.to_str()?, "%Y-%m-%d").ok()) else { continue };
                let day_ns = day.and_hms_opt(0, 0, 0).context("midnight")?.and_utc().timestamp() * 1_000_000_000;
                for hour_dir in entries(&date_dir) {
                    let Some(hour) = hour_dir.file_name().and_then(|n| n.to_str()?.parse::<i64>().ok()) else { continue };
                    let present: Vec<_> = entries(&hour_dir).into_iter().filter(|p| p.extension().is_some_and(|e| e == "parquet")).collect();
                    if day_ns + (hour + 1) * HOUR > before_ns || present.is_empty() {
                        continue;
                    }
                    let kept = target.join(&relative).join(date_dir.file_name().context("date")?).join(hour_dir.file_name().context("hour")?);
                    std::fs::create_dir_all(&kept)?;
                    for file in &present {
                        let (to, size) = (kept.join(file.file_name().context("file")?), file.metadata()?.len());
                        if to.metadata().is_ok_and(|m| m.len() == size) {
                            continue;
                        }
                        let partial = to.with_extension("tmp");
                        ensure!(std::fs::copy(file, &partial)? == size, "{}: short copy", file.display());
                        std::fs::rename(&partial, &to)?;
                        (files, bytes) = (files + 1, bytes + size);
                    }
                    for stale in entries(&kept).into_iter().filter(|p| !present.iter().any(|f| f.file_name() == p.file_name())) {
                        std::fs::remove_file(stale)?;
                    }
                }
            }
        }
    }
    Ok((files, bytes))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hours_are_mirrored_once_final_and_survive_the_hub_deleting_them() {
        let root = std::env::temp_dir().join(format!("avmm-preserve-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let (source, target) = (root.join("hub"), root.join("kept"));
        let hour = |n: &str| source.join("events/X/trades/1970-01-01").join(n);
        for (dir, file) in [("00", "1-a.parquet"), ("00", "2-a.parquet"), ("05", "9-a.parquet")] {
            std::fs::create_dir_all(hour(dir)).unwrap();
            std::fs::write(hour(dir).join(file), file).unwrap();
        }
        std::fs::create_dir_all(source.join("events/X/bbo/1970-01-01/00")).unwrap();
        std::fs::write(source.join("events/X/bbo/1970-01-01/00/1-a.parquet"), "unused stream").unwrap();
        let coins = ["X".to_string()];
        assert_eq!(preserve(&source, &target, &coins, 3 * HOUR).unwrap(), (2, 22), "hour 05 has not ended, bbo is not read");
        assert_eq!(preserve(&source, &target, &coins, 3 * HOUR).unwrap(), (0, 0), "nothing new");

        // The hub compacts hour 00: the mirror follows. Then it deletes the hour: the copy stays.
        std::fs::remove_file(hour("00").join("1-a.parquet")).unwrap();
        std::fs::rename(hour("00").join("2-a.parquet"), hour("00").join("compact-1.parquet")).unwrap();
        assert_eq!(preserve(&source, &target, &coins, 3 * HOUR).unwrap().0, 1);
        let kept = target.join("events/X/trades/1970-01-01/00");
        assert_eq!(entries(&kept).len(), 1);
        std::fs::remove_dir_all(hour("00")).unwrap();
        preserve(&source, &target, &coins, 3 * HOUR).unwrap();
        assert!(kept.join("compact-1.parquet").is_file());
        std::fs::remove_dir_all(&root).unwrap();
    }
}
