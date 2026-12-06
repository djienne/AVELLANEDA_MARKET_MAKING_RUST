//! Reader for the shared Hyperliquid hub archive (`HYPERLIQUID_DATA/data/hub`).
//!
//! Layout: `events/<coin>/<stream>/<YYYY-MM-DD>/<HH>/*.parquet`; the hour is the UTC hour
//! of *receipt*. Every stream has one schema and keeps the native frame in `payload`.
//! Published files are immutable. Parts of an elapsed hour are later merged into
//! `compact-*.parquet`, and both can coexist briefly, so events are deduplicated on
//! `event_id`. The reference reader is the hub's `hl_reader.py`.
use std::collections::HashSet;
use std::io::ErrorKind;
use std::path::{Path, PathBuf};

use anyhow::{bail, ensure, Context, Result};
use arrow_array::cast::AsArray;
use arrow_array::types::Int64Type;
use arrow_array::Array;
use chrono::NaiveDate;
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
use parquet::arrow::ProjectionMask;

use serde::{Deserialize, Serialize};

use crate::hl::messages::{AssetCtx, Frame, Funding as FundingMsg, L2Book, Level, Trade as TradeMsg};
use crate::time::{DAY, HOUR};

/// Levels kept per side. The fast feed (`l2_fast`) carries at most five.
/// Ceiling: reading `l2_slow` (20 levels) needs a larger DEPTH or a second type.
pub const DEPTH: usize = 5;

/// `(session, sequence)`: the hub's `event_id`, `"<32 hex>:<sequence>"`.
pub type EventId = (u128, i64);

pub fn parse_event_id(text: &str) -> Result<EventId> {
    let (session, sequence) = text.split_once(':').context("event_id without ':'")?;
    Ok((u128::from_str_radix(session, 16)?, sequence.parse()?))
}

/// One archived frame, borrowed from its Parquet batch.
pub struct Row<'a> {
    pub id: EventId,
    pub exchange_ms: Option<i64>,
    pub received_ns: i64,
    pub payload: &'a str,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Side {
    pub n: usize,
    pub px: [f64; DEPTH],
    pub sz: [f64; DEPTH],
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct Book {
    pub exchange_ms: Option<i64>,
    pub received_ns: i64,
    pub bids: Side,
    pub asks: Side,
}

impl Book {
    pub fn mid(&self) -> f64 {
        (self.bids.px[0] + self.asks.px[0]) / 2.0
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Trade {
    pub exchange_ms: i64,
    pub received_ns: i64,
    /// Aggressor side.
    pub buy: bool,
    pub px: f64,
    pub sz: f64,
    pub tid: u64,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Ctx {
    pub received_ns: i64,
    pub funding: Option<f64>,
    pub mark: f64,
    pub oracle: Option<f64>,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Funding {
    pub exchange_ms: i64,
    pub received_ns: i64,
    pub rate: f64,
}

/// Market definition as the hub publishes it hourly: precision, base-tier fees, minimums.
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
pub struct Market {
    pub symbol: String,
    #[serde(with = "crate::time::iso")]
    pub timestamp: i64,
    pub sz_decimals: u32,
    pub maker_fee: f64,
    pub taker_fee: f64,
    pub min_amount: f64,
    pub min_notional: f64,
}

/// Python `urllib.parse.quote(coin, safe='@_-')`: keeps spot `@index` names, encodes `:` and `/`.
pub fn coin_key(coin: &str) -> String {
    let mut out = String::new();
    for byte in coin.bytes() {
        if byte.is_ascii_alphanumeric() || b"_.-~@".contains(&byte) {
            out.push(byte as char);
        } else {
            out.push_str(&format!("%{byte:02X}"));
        }
    }
    out
}

fn side(levels: &[Level], bid: bool) -> Result<Side> {
    let mut out = Side { n: levels.len().min(DEPTH), ..Side::default() };
    for (i, level) in levels.iter().take(DEPTH).enumerate() {
        ensure!(level.px.is_finite() && level.sz.is_finite() && level.px > 0.0 && level.sz > 0.0, "invalid visible depth");
        // Best first: bids never rise, asks never fall.
        ensure!(i == 0 || if bid { level.px <= out.px[i - 1] } else { level.px >= out.px[i - 1] }, "unsorted depth");
        (out.px[i], out.sz[i]) = (level.px, level.sz);
    }
    Ok(out)
}

/// One or more archive roots with the hub layout (the live hub mount, preserved copies).
pub struct Hub {
    roots: Vec<PathBuf>,
    /// Open only the receipt hours a range touches (see `by_receipt`).
    exact: bool,
}

impl Hub {
    pub fn new(roots: Vec<PathBuf>) -> Self {
        Self { roots, exact: false }
    }

    /// A reader for callers that select rows by receipt time. Rows live in the hour they
    /// were received in, so only the hours the range touches are opened. The default also
    /// opens the hour before and the hour after, for callers that select by exchange
    /// time: an event can be received in the next hour.
    pub fn by_receipt(&self) -> Self {
        Self { roots: self.roots.clone(), exact: true }
    }

    /// Perp coins in the archive. Spot `@n` markets, pairs and namespaced (builder) markets,
    /// whose directory names are percent-encoded, are left out.
    pub fn perps(&self) -> Result<Vec<String>> {
        let mut coins = Vec::new();
        for root in &self.roots {
            for path in list(&root.join("events"))? {
                if let Some(coin) = name(&path).filter(|n| path.is_dir() && !n.starts_with(['@', '_']) && !n.contains('%')) {
                    coins.push(coin.to_string());
                }
            }
        }
        coins.sort();
        coins.dedup();
        Ok(coins)
    }

    /// Parquet files in the hour partitions that overlap `[start_ms, end_ms]`, in time order.
    /// Same rule as `hl_reader.files`: rows are not filtered, only whole hour directories,
    /// except that in an hour still made of write-ahead-log parts (named by the log's start
    /// time) a part is left out when the next one starts before `start_ms`: all its rows
    /// were received earlier. A follower then reads one new part a minute, not the hour.
    pub fn files(&self, coin: &str, stream: &str, start_ms: i64, end_ms: i64) -> Result<Vec<PathBuf>> {
        let (mut found, mut known, mut present) = (Vec::new(), HashSet::new(), false);
        for root in &self.roots {
            let base = root.join("events").join(coin_key(coin)).join(stream);
            if !base.is_dir() {
                continue;
            }
            present = true;
            for date_dir in list(&base)? {
                let Some(date) = name(&date_dir).and_then(|n| NaiveDate::parse_from_str(n, "%Y-%m-%d").ok()) else { continue };
                let day_ms = date.and_hms_opt(0, 0, 0).context("midnight")?.and_utc().timestamp_millis();
                if day_ms + 86_400_000 < start_ms || day_ms > end_ms {
                    continue;
                }
                for hour_dir in list(&date_dir)? {
                    let Some(hour) = name(&hour_dir).and_then(|n| n.parse::<i64>().ok()) else { continue };
                    let hour_ms = day_ms + hour * 3_600_000;
                    let pad = if self.exact { -1 } else { 0 };
                    if hour_ms + 3_600_000 + pad < start_ms || hour_ms - pad > end_ms {
                        continue;
                    }
                    // A file another root already gave (a preserved copy of the same hour) is read once.
                    let files: Vec<PathBuf> = list(&hour_dir)?.into_iter().filter(|p| p.extension().is_some_and(|e| e == "parquet"))
                        .filter(|p| known.insert((date, hour, p.file_name().map(std::ffi::OsStr::to_os_string)))).collect();
                    let started = |p: &PathBuf| name(p)?.split_once('-')?.0.parse::<i64>().ok();
                    let mut starts: Vec<i64> = files.iter().filter_map(started).collect();
                    starts.sort_unstable();
                    found.extend(files.into_iter().filter(|p| started(p).is_none_or(|start| {
                        starts.get(starts.partition_point(|s| *s <= start)).is_none_or(|next| *next > start_ms * 1_000_000)
                    })));
                }
            }
        }
        // Books and prints exist for every market the hub follows: without their directory
        // the archive is not there, and reading it as a quiet market would be wrong.
        ensure!(present || !matches!(stream, "l2_fast" | "trades"), "{coin}/{stream} is not in the archive (is it mounted?)");
        Ok(found)
    }

    /// Receipt time before which every row of every stream is published, judged from one
    /// busy stream of `coin`: the start of its second-newest write-ahead-log part.
    /// The hub seals a log about once a minute, names its parts by the log's start time and
    /// publishes a log's streams together, one log after another. So once a part of log
    /// n+1 is visible, log n is complete for every stream; and rows received before log n
    /// began are in log n-1 or earlier unless the writer ran more than a minute behind.
    /// (The newest part's own start is not enough: its sibling streams may still be on
    /// their way, and a busy writer puts rows received just before a rotation in the new log.)
    /// `None`: fewer than two uncompacted parts in the two newest hours, so nothing is being written.
    /// An archive without the stream at all is an error: more likely unmounted than empty.
    pub fn watermark(&self, coin: &str, stream: &str) -> Result<Option<i64>> {
        let (mut starts, mut present) = (Vec::new(), false);
        for root in &self.roots {
            let base = root.join("events").join(coin_key(coin)).join(stream);
            if !base.is_dir() {
                continue;
            }
            present = true;
            // Newest first, across the date boundary.
            let mut hours = Vec::new();
            for date in list(&base)?.into_iter().rev().take(2) {
                hours.extend(list(&date)?.into_iter().rev());
            }
            for hour in hours.iter().take(2) {
                starts.extend(list(hour)?.into_iter().filter_map(|p| name(&p)?.split_once('-')?.0.parse::<i64>().ok()));
            }
        }
        ensure!(present, "{coin}/{stream} is not in the archive (is it mounted?)");
        // A part two roots both hold (a preserved copy) is one part.
        starts.sort_unstable();
        starts.dedup();
        Ok(starts.len().checked_sub(2).map(|second_newest| starts[second_newest]))
    }

    /// Calls `visit` once per distinct event, in file order.
    pub fn for_each(&self, coin: &str, stream: &str, start_ms: i64, end_ms: i64,
                    mut visit: impl FnMut(&Row) -> Result<()>) -> Result<()> {
        let mut seen = HashSet::new();
        for path in self.files(coin, stream, start_ms, end_ms)? {
            // A file is read whole, then decoded: the archive sits on a network-like mount
            // (9p on this PC) where the decoder's many small reads cost a round trip each.
            match std::fs::read(&path) {
                Ok(bytes) => read(bytes.into(), &mut seen, &mut visit).with_context(|| path.display().to_string())?,
                // The hub compacted this hour after it was listed: its rows are in compact-*.
                Err(error) if error.kind() == ErrorKind::NotFound => {
                    let parent = path.parent().context("partition directory")?;
                    let compacts: Vec<PathBuf> = list(parent)?.into_iter().filter(|p| name(p).is_some_and(|n| n.starts_with("compact-") && n.ends_with(".parquet"))).collect();
                    // Gone, and nothing in its place: the rows are missing, not absent.
                    ensure!(!compacts.is_empty(), "{} vanished and no compacted file replaces it", path.display());
                    for compact in compacts {
                        read(std::fs::read(&compact)?.into(), &mut seen, &mut visit).with_context(|| compact.display().to_string())?;
                    }
                }
                Err(error) => return Err(error).with_context(|| path.display().to_string()),
            }
        }
        Ok(())
    }

    /// Fast-feed books in receipt order. Fails closed on an invalid or crossed book, as the
    /// Python loader does.
    pub fn books(&self, coin: &str, start_ms: i64, end_ms: i64) -> Result<Vec<Book>> {
        let mut out = Vec::new();
        self.for_each(coin, "l2_fast", start_ms, end_ms, |row| {
            let frame: Frame<L2Book> = serde_json::from_str(row.payload)?;
            let book = Book { exchange_ms: row.exchange_ms, received_ns: row.received_ns,
                              bids: side(&frame.data.levels[0], true)?, asks: side(&frame.data.levels[1], false)? };
            ensure!(book.bids.n > 0 && book.asks.n > 0 && book.bids.px[0] < book.asks.px[0], "empty or crossed book");
            out.push(book);
            Ok(())
        })?;
        out.sort_by_key(|b| b.received_ns);
        Ok(out)
    }

    /// Trades in receipt order; the earliest receipt of each `(time, tid)` is kept, because
    /// the venue re-sends recent trades on every resubscribe.
    pub fn trades(&self, coin: &str, start_ms: i64, end_ms: i64) -> Result<Vec<Trade>> {
        let mut out = Vec::new();
        self.for_each(coin, "trades", start_ms, end_ms, |row| {
            let frame: Frame<Vec<TradeMsg>> = serde_json::from_str(row.payload)?;
            for t in frame.data {
                ensure!(t.px.is_finite() && t.sz.is_finite() && t.px > 0.0 && t.sz > 0.0, "invalid trade");
                let buy = match t.side { 'B' => true, 'A' => false, other => bail!("unknown trade side {other}") };
                out.push(Trade { exchange_ms: t.time, received_ns: row.received_ns, buy, px: t.px, sz: t.sz, tid: t.tid });
            }
            Ok(())
        })?;
        out.sort_by_key(|t| t.received_ns);
        let mut seen = HashSet::new();
        out.retain(|t| seen.insert((t.exchange_ms, t.tid)));
        Ok(out)
    }

    /// Asset contexts in receipt order. The venue gives them no exchange time.
    pub fn contexts(&self, coin: &str, start_ms: i64, end_ms: i64) -> Result<Vec<Ctx>> {
        let mut out = Vec::new();
        self.for_each(coin, "activeAssetCtx", start_ms, end_ms, |row| {
            let ctx = serde_json::from_str::<Frame<AssetCtx>>(row.payload)?.data.ctx;
            out.push(Ctx { received_ns: row.received_ns, funding: ctx.funding, mark: ctx.mark_px, oracle: ctx.oracle_px });
            Ok(())
        })?;
        out.sort_by_key(|c| c.received_ns);
        Ok(out)
    }

    /// Settled hourly funding in receipt order (rows arrive hours after the funding time).
    pub fn funding(&self, coin: &str, start_ms: i64, end_ms: i64) -> Result<Vec<Funding>> {
        let mut out = Vec::new();
        self.for_each(coin, "funding", start_ms, end_ms, |row| {
            let msg = serde_json::from_str::<Frame<FundingMsg>>(row.payload)?.data;
            out.push(Funding { exchange_ms: row.exchange_ms.unwrap_or(msg.time), received_ns: row.received_ns, rate: msg.funding_rate });
            Ok(())
        })?;
        out.sort_by_key(|f| f.received_ns);
        Ok(out)
    }

    /// Latest market definition published and received by `asof_ns`, looking back one day
    /// (the last two hours first: the hub publishes it hourly). `None`: the archive holds
    /// none, which is a fact about the data; an error is a failed read, worth a retry.
    pub fn market_known(&self, coin: &str, asof_ns: i64) -> Result<Option<Market>> {
        let mut best: Option<Market> = None;
        for lookback in [2 * HOUR, DAY] {
            self.for_each(coin, "metadata", (asof_ns - lookback) / 1_000_000, asof_ns / 1_000_000, |row| {
                if row.received_ns <= asof_ns {
                    let market = serde_json::from_str::<Frame<Market>>(row.payload)?.data;
                    if market.timestamp <= asof_ns && best.as_ref().is_none_or(|b| market.timestamp > b.timestamp) {
                        best = Some(market);
                    }
                }
                Ok(())
            })?;
            if best.is_some() {
                break;
            }
        }
        Ok(best)
    }

    pub fn market(&self, coin: &str, asof_ns: i64) -> Result<Market> {
        self.market_known(coin, asof_ns)?.context("No market metadata known at the requested cutoff")
    }
}

fn name(path: &Path) -> Option<&str> {
    path.file_name()?.to_str()
}

fn list(directory: &Path) -> Result<Vec<PathBuf>> {
    let mut entries = std::fs::read_dir(directory).with_context(|| directory.display().to_string())?
        .map(|entry| entry.map(|e| e.path())).collect::<std::io::Result<Vec<_>>>()?;
    entries.sort();
    Ok(entries)
}

fn read(file: bytes::Bytes, seen: &mut HashSet<EventId>, visit: &mut impl FnMut(&Row) -> Result<()>) -> Result<()> {
    let builder = ParquetRecordBatchReaderBuilder::try_new(file)?;
    let mask = ProjectionMask::columns(builder.parquet_schema(), ["event_id", "exchange_ms", "received_ns", "payload"]);
    for batch in builder.with_projection(mask).build()? {
        let batch = batch?;
        let column = |name: &str| batch.column_by_name(name).with_context(|| format!("missing column {name}"));
        let ids = column("event_id")?.as_string_opt::<i32>().context("event_id is not a string")?;
        let payloads = column("payload")?.as_string_opt::<i32>().context("payload is not a string")?;
        let exchange = column("exchange_ms")?.as_primitive_opt::<Int64Type>().context("exchange_ms is not int64")?;
        let received = column("received_ns")?.as_primitive_opt::<Int64Type>().context("received_ns is not int64")?;
        for i in 0..batch.num_rows() {
            let id = parse_event_id(ids.value(i))?;
            if seen.insert(id) {
                let row = Row { id, exchange_ms: exchange.is_valid(i).then(|| exchange.value(i)),
                                received_ns: received.value(i), payload: payloads.value(i) };
                visit(&row).with_context(|| format!("event {}", ids.value(i)))?;
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn coin_key_matches_python_quote() {
        assert_eq!(coin_key("MNT"), "MNT");
        assert_eq!(coin_key("@232"), "@232");
        assert_eq!(coin_key("xyz:SP500"), "xyz%3ASP500");
        assert_eq!(coin_key("PURR/USDC"), "PURR%2FUSDC");
    }

    /// Parts wholly received before the requested start are skipped; a compacted hour is not.
    #[test]
    fn finished_parts_before_the_start_are_skipped() {
        let root = std::env::temp_dir().join(format!("avmm-hub-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let hour = root.join("events/X/l2_fast/1970-01-01/00");
        std::fs::create_dir_all(&hour).unwrap();
        let minute = 60_000_000_000i64;
        for file in [format!("{}-a.parquet", 0), format!("{minute}-a.parquet"), format!("{}-a.parquet", 2 * minute), "compact-1.parquet".into()] {
            std::fs::write(hour.join(file), b"").unwrap();
        }
        let listed = |start_ms: i64| -> Vec<String> {
            Hub::new(vec![root.clone()]).files("X", "l2_fast", start_ms, 3_600_000).unwrap().iter().map(|p| name(p).unwrap().to_string()).collect()
        };
        assert_eq!(listed(0).len(), 4);
        assert_eq!(listed(60_000).len(), 3, "the first part ended exactly at the start");
        assert_eq!(listed(90_000), ["120000000000-a.parquet", "60000000000-a.parquet", "compact-1.parquet"]);
        assert_eq!(listed(10 * 60_000), ["120000000000-a.parquet", "compact-1.parquet"], "the last part may still receive rows");
        std::fs::remove_dir_all(&root).unwrap();
    }

    /// A receipt-time range of exactly one hour opens that hour; the default reader also
    /// opens its neighbours.
    #[test]
    fn a_receipt_range_opens_only_the_hours_it_touches() {
        let root = std::env::temp_dir().join(format!("avmm-hours-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        for hour in ["00", "01", "02"] {
            let directory = root.join("events/X/trades/1970-01-01").join(hour);
            std::fs::create_dir_all(&directory).unwrap();
            std::fs::write(directory.join("compact-1.parquet"), b"").unwrap();
        }
        let hub = Hub::new(vec![root.clone()]);
        let hours = |hub: &Hub, start_ms: i64, end_ms: i64| -> Vec<String> {
            hub.files("X", "trades", start_ms, end_ms).unwrap().iter().map(|p| name(p.parent().unwrap()).unwrap().to_string()).collect()
        };
        assert_eq!(hours(&hub, 3_600_000, 7_200_000), ["00", "01", "02"]);
        assert_eq!(hours(&hub.by_receipt(), 3_600_000, 7_200_000), ["01"]);
        assert_eq!(hours(&hub.by_receipt(), 3_599_999, 7_200_001), ["00", "01", "02"]);
        std::fs::remove_dir_all(&root).unwrap();
    }

    /// The follower may read up to the start of the second-newest part, also across an hour.
    #[test]
    fn watermark_is_the_second_newest_part() {
        let root = std::env::temp_dir().join(format!("avmm-watermark-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let stream = root.join("events/X/l2_fast");
        let hub = Hub::new(vec![root.clone()]);
        let touch_on = |date: &str, hour: &str, file: &str| {
            let directory = stream.join(date).join(hour);
            std::fs::create_dir_all(&directory).unwrap();
            std::fs::write(directory.join(file), b"").unwrap();
        };
        let touch = |hour: &str, file: &str| touch_on("1970-01-01", hour, file);
        touch("00", "compact-1.parquet");
        assert_eq!(hub.watermark("X", "l2_fast").unwrap(), None, "a compacted hour alone: nothing is being written");
        touch("01", "100-a.parquet");
        assert_eq!(hub.watermark("X", "l2_fast").unwrap(), None, "one part: its log may still be publishing");
        touch("01", "160-a.parquet");
        assert_eq!(hub.watermark("X", "l2_fast").unwrap(), Some(100));
        touch("02", "220-a.parquet");
        assert_eq!(hub.watermark("X", "l2_fast").unwrap(), Some(160), "the second-newest part is in the hour before");
        // Old hours may keep their parts for a long time; only the two newest hours count,
        // also when they lie on the next date.
        touch("23", "500-a.parquet");
        touch("23", "560-a.parquet");
        touch_on("1970-01-02", "00", "compact-1.parquet");
        touch_on("1970-01-02", "01", "900-a.parquet");
        assert_eq!(hub.watermark("X", "l2_fast").unwrap(), None, "one part in the two newest hours");
        touch_on("1970-01-02", "01", "960-a.parquet");
        assert_eq!(hub.watermark("X", "l2_fast").unwrap(), Some(900));
        std::fs::remove_dir_all(&root).unwrap();
    }

    #[test]
    fn event_id_round_trip() {
        let id = parse_event_id("adfd6e39d94e4dde9b6811afacee057d:14949128").unwrap();
        assert_eq!(id.1, 14_949_128);
        assert_eq!(format!("{:032x}:{}", id.0, id.1), "adfd6e39d94e4dde9b6811afacee057d:14949128");
    }
}
