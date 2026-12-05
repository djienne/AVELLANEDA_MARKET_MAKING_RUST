//! One UTC day of calibration-sufficient observations for one coin: the causal one-second
//! mid grid and the trades. Window statistics at any order size, window length or markout
//! horizon follow from these, at a small fraction of the raw book data, so they can be
//! kept after the hub's 90-day retention deletes the books.
use anyhow::{ensure, Result};

use super::grid::{clocks, mid_grid, quotes, Top, TradeObs};
use crate::data::hub::{Hub, Market};
use crate::time::{DAY, SECOND};

#[derive(Clone, Debug)]
pub struct DayObs {
    pub day_ns: i64,
    /// One-second mids over `[day, day + 24 h]`, both ends included; `NaN` = unobserved.
    pub mid: Vec<f64>,
    /// Trades with event time in `[day, day + 24 h]`, whenever received, in (event, receipt) order.
    pub trades: Vec<TradeObs>,
    /// Book snapshots behind the grid, and their median mid and half-spread (bp of mid).
    pub books: usize,
    pub median_mid: f64,
    pub median_half_spread_bp: f64,
    pub market: Market,
}

pub fn median(mut values: Vec<f64>) -> f64 {
    values.retain(|v| !v.is_nan());
    values.sort_by(f64::total_cmp);
    match values.len() {
        0 => f64::NAN,
        n if n % 2 == 1 => values[n / 2],
        n => (values[n / 2 - 1] + values[n / 2]) / 2.0,
    }
}

/// Observe one day from the hub archive. A day without books or without any trade rows is
/// an error: a missing day is absent, not zero activity.
pub fn observe_day(hub: &Hub, coin: &str, day_ns: i64) -> Result<DayObs> {
    let end = day_ns + DAY;
    let (start_ms, end_ms) = (day_ns / 1_000_000, end / 1_000_000);
    let tops: Vec<Top> = hub.books(coin, start_ms, end_ms)?.iter().map(Top::from).collect();
    let quotes = quotes(&tops, day_ns, end);
    ensure!(!quotes.is_empty(), "No published books in the day");
    let raw = hub.trades(coin, start_ms, end_ms)?;
    ensure!(!raw.is_empty(), "No published trades around the day");
    let mut trades: Vec<TradeObs> = raw.iter().filter_map(|t| {
        let (event_ns, _, clock_valid) = clocks(Some(t.exchange_ms), t.received_ns);
        (day_ns..=end).contains(&event_ns)
            .then_some(TradeObs { event_ns, received_ns: t.received_ns, clock_valid, buy: t.buy, px: t.px, sz: t.sz })
    }).collect();
    trades.sort_by_key(|t| (t.event_ns, t.received_ns));
    // Definitions change rarely: fall back to the latest one if none was archived that day.
    let market = hub.market(coin, end).or_else(|_| hub.market(coin, crate::time::now_ns()))?;
    Ok(DayObs {
        day_ns, mid: mid_grid(&quotes, day_ns, end, SECOND).mid, trades, books: quotes.len(),
        median_mid: median(quotes.iter().map(|q| q.mid).collect()),
        median_half_spread_bp: median(quotes.iter().map(|q| 1e4 * q.spread / 2.0 / q.mid).collect()),
        market,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn median_ignores_missing_values() {
        assert_eq!(median(vec![3.0, f64::NAN, 1.0]), 2.0);
        assert_eq!(median(vec![5.0, 1.0, 3.0]), 3.0);
        assert!(median(vec![f64::NAN]).is_nan());
    }
}
