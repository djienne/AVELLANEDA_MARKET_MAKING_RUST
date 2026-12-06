//! Per coin-day cache of `DayObs`:
//! `mid1s/<coin>/<date>.parquet` (t_ns, mid) and `trades/<coin>/<date>.parquet`
//! (event_ns, received_ns, buy, px, sz). Day-level facts ride as file notes on the mid table.
//! Only complete past days are cached, so a cached day never changes.
use std::path::{Path, PathBuf};
use std::sync::Arc;

use anyhow::{Context, Result};
use arrow_array::cast::AsArray;
use arrow_array::types::{Float64Type, Int64Type};
use arrow_array::{ArrayRef, BooleanArray, Float64Array, Int64Array, RecordBatch, StringArray};

use super::parquet;
use crate::calib::day::{observe_day, DayObs};
use crate::calib::grid::{clocks, TradeObs};
use crate::data::hub::{coin_key, Hub, Market};
use crate::time::{format_iso, now_ns, DAY, HOUR, SECOND};

pub struct ObsStore {
    root: PathBuf,
}

fn column<'a>(batch: &'a RecordBatch, name: &str) -> Result<&'a ArrayRef> {
    batch.column_by_name(name).with_context(|| format!("missing column {name}"))
}

impl ObsStore {
    pub fn new(root: impl Into<PathBuf>) -> Self {
        Self { root: root.into() }
    }

    fn path(&self, table: &str, coin: &str, day_ns: i64) -> PathBuf {
        self.root.join(table).join(coin_key(coin)).join(format!("{}.parquet", &format_iso(day_ns)[..10]))
    }

    /// The cached day, or observe it from the hub and cache it once it is complete
    /// (two hours after the day ends, when late receipts have been published).
    /// `None`: the archive has no such day.
    pub fn day(&self, hub: &Hub, coin: &str, day_ns: i64) -> Result<Option<DayObs>> {
        if let Some(cached) = self.load(coin, day_ns)? {
            return Ok(Some(cached));
        }
        let obs = observe_day(hub, coin, day_ns)?;
        if let Some(obs) = obs.as_ref().filter(|_| now_ns() >= day_ns + DAY + 2 * HOUR) {
            self.save(coin, obs)?;
        }
        Ok(obs)
    }

    pub fn save(&self, coin: &str, obs: &DayObs) -> Result<()> {
        let coins = |rows: usize| Arc::new(StringArray::from(vec![coin; rows])) as ArrayRef;
        let trades = &obs.trades;
        let batch = RecordBatch::try_from_iter([
            ("coin", coins(trades.len())),
            ("event_ns", Arc::new(Int64Array::from_iter_values(trades.iter().map(|t| t.event_ns))) as ArrayRef),
            ("received_ns", Arc::new(Int64Array::from_iter_values(trades.iter().map(|t| t.received_ns)))),
            ("buy", Arc::new(BooleanArray::from_iter(trades.iter().map(|t| Some(t.buy))))),
            ("px", Arc::new(Float64Array::from_iter_values(trades.iter().map(|t| t.px)))),
            ("sz", Arc::new(Float64Array::from_iter_values(trades.iter().map(|t| t.sz)))),
        ])?;
        parquet::write(&self.path("trades", coin, obs.day_ns), &batch, &["event_ns", "received_ns"], &[])?;
        let batch = RecordBatch::try_from_iter([
            ("coin", coins(obs.mid.len())),
            ("t_ns", Arc::new(Int64Array::from_iter_values((0..obs.mid.len() as i64).map(|i| obs.day_ns + i * SECOND))) as ArrayRef),
            ("mid", Arc::new(Float64Array::from_iter_values(obs.mid.iter().copied()))),
        ])?;
        // Written last: its presence marks the day as complete.
        parquet::write(&self.path("mid1s", coin, obs.day_ns), &batch, &["t_ns"], &[
            ("books", obs.books.to_string()), ("median_mid", obs.median_mid.to_string()),
            ("median_half_spread_bp", obs.median_half_spread_bp.to_string()),
            ("market", serde_json::to_string(&obs.market)?),
        ])
    }

    pub fn load(&self, coin: &str, day_ns: i64) -> Result<Option<DayObs>> {
        let path = self.path("mid1s", coin, day_ns);
        if !path.is_file() {
            return Ok(None);
        }
        let read = |path: &Path| parquet::read(path).with_context(|| path.display().to_string());
        let (batches, notes) = read(&path)?;
        let note = |key: &str| notes.get(key).with_context(|| format!("{}: missing note {key}", path.display()));
        let mut mid = Vec::new();
        for batch in &batches {
            mid.extend(column(batch, "mid")?.as_primitive_opt::<Float64Type>().context("mid is not float64")?.values());
        }
        let mut trades = Vec::new();
        for batch in &read(&self.path("trades", coin, day_ns))?.0 {
            let ints = |name: &str| Ok::<_, anyhow::Error>(column(batch, name)?.as_primitive_opt::<Int64Type>().context("not int64")?.values().clone());
            let floats = |name: &str| Ok::<_, anyhow::Error>(column(batch, name)?.as_primitive_opt::<Float64Type>().context("not float64")?.values().clone());
            let (event, received, px, sz) = (ints("event_ns")?, ints("received_ns")?, floats("px")?, floats("sz")?);
            let buy = column(batch, "buy")?.as_boolean_opt().context("buy is not boolean")?;
            for i in 0..batch.num_rows() {
                let clock_valid = clocks(Some(event[i] / 1_000_000), received[i]).2;
                trades.push(TradeObs { event_ns: event[i], received_ns: received[i], clock_valid, buy: buy.value(i), px: px[i], sz: sz[i] });
            }
        }
        let market: Market = serde_json::from_str(note("market")?)?;
        Ok(Some(DayObs { day_ns, mid, trades, books: note("books")?.parse()?, median_mid: note("median_mid")?.parse()?,
                         median_half_spread_bp: note("median_half_spread_bp")?.parse()?, market }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn day_round_trips_exactly() {
        let market = Market { symbol: "X/USDC:USDC".into(), timestamp: 5, sz_decimals: 1, maker_fee: 0.00015,
                              taker_fee: 0.00045, min_amount: 0.1, min_notional: 10.0 };
        let trade = |event_ns, received_ns, buy| TradeObs { event_ns, received_ns, clock_valid: true, buy, px: 0.1 + 0.2, sz: 1.0 / 3.0 };
        let obs = DayObs { day_ns: 1_796_169_600 * SECOND, mid: vec![f64::NAN, 0.38965, 0.389_655, f64::NAN],
                           trades: vec![trade(1_796_169_601 * SECOND, 1_796_169_601 * SECOND + 7, true), trade(1_796_169_602 * SECOND, 1_796_169_700 * SECOND, false)],
                           books: 3, median_mid: 0.389_652_5, median_half_spread_bp: 1.0 / 7.0, market };
        let root = std::env::temp_dir().join(format!("avmm-obs-{}", std::process::id()));
        let store = ObsStore::new(&root);
        assert!(store.load("X", obs.day_ns).unwrap().is_none());
        store.save("X", &obs).unwrap();
        let back = store.load("X", obs.day_ns).unwrap().unwrap();
        std::fs::remove_dir_all(&root).unwrap();
        // Bit-exact: NaN gaps, awkward floats and both clocks survive.
        assert_eq!(back.mid.iter().map(|m| m.to_bits()).collect::<Vec<_>>(), obs.mid.iter().map(|m| m.to_bits()).collect::<Vec<_>>());
        assert_eq!(format!("{:?}", back.trades), format!("{:?}", obs.trades));
        assert_eq!((back.books, back.median_mid, back.median_half_spread_bp, back.market), (3, obs.median_mid, obs.median_half_spread_bp, obs.market));
    }
}
