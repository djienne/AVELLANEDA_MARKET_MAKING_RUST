//! Causal clocks and mid-price grids (ported from `scripts/utils.py`).
//!
//! Times are UTC nanoseconds. An observation is usable at a grid time only if it was
//! *received strictly before* that time and is at most two seconds old.
use crate::data::hub::{Book, Trade};
use crate::time::SECOND;

/// A book older than this cannot supply a fresh observation.
pub const MAX_AGE: i64 = 2 * SECOND;

/// `(event time, availability time, clock valid)` of an archived observation.
/// The clock is rejected when the venue time is missing or more than 1 s ahead of receipt.
/// Without a venue time the receipt time stands in as the event time.
pub fn clocks(exchange_ms: Option<i64>, received_ns: i64) -> (i64, i64, bool) {
    match exchange_ms {
        Some(ms) => {
            let event = ms * 1_000_000;
            (event, event.max(received_ns), event - received_ns <= SECOND)
        }
        None => (received_ns, received_ns, false),
    }
}

/// Top of book as archived: the only part of a book the estimator needs.
#[derive(Clone, Copy, Debug)]
pub struct Top {
    pub exchange_ms: Option<i64>,
    pub received_ns: i64,
    pub mid: f64,
    /// Best ask minus best bid, price units.
    pub spread: f64,
}

impl From<&Book> for Top {
    fn from(book: &Book) -> Self {
        Self { exchange_ms: book.exchange_ms, received_ns: book.received_ns, mid: book.mid(),
               spread: book.asks.px[0] - book.bids.px[0] }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Quote {
    pub event_ns: i64,
    pub received_ns: i64,
    pub available_ns: i64,
    pub clock_valid: bool,
    pub mid: f64,
    pub spread: f64,
}

/// Quotes with event time in `[start, end]` and available by `end`, in (event, receipt)
/// order without duplicates.
pub fn quotes(tops: &[Top], start_ns: i64, end_ns: i64) -> Vec<Quote> {
    let mut out: Vec<Quote> = tops.iter().filter_map(|top| {
        let (event_ns, available_ns, clock_valid) = clocks(top.exchange_ms, top.received_ns);
        (event_ns >= start_ns && event_ns <= end_ns && available_ns <= end_ns)
            .then_some(Quote { event_ns, received_ns: top.received_ns, available_ns, clock_valid, mid: top.mid, spread: top.spread })
    }).collect();
    out.sort_by_key(|q| (q.event_ns, q.received_ns));
    out.dedup_by_key(|q| (q.event_ns, q.received_ns));
    out
}

#[derive(Clone, Copy, Debug)]
pub struct TradeObs {
    pub event_ns: i64,
    pub received_ns: i64,
    pub clock_valid: bool,
    pub buy: bool,
    pub px: f64,
    pub sz: f64,
}

/// Trades with event time in `[start, end]` and available by `end`, in (event, receipt) order.
pub fn trade_obs(trades: &[Trade], start_ns: i64, end_ns: i64) -> Vec<TradeObs> {
    let mut out: Vec<TradeObs> = trades.iter().filter_map(|t| {
        let (event_ns, available_ns, clock_valid) = clocks(Some(t.exchange_ms), t.received_ns);
        (event_ns >= start_ns && event_ns <= end_ns && available_ns <= end_ns)
            .then_some(TradeObs { event_ns, received_ns: t.received_ns, clock_valid, buy: t.buy, px: t.px, sz: t.sz })
    }).collect();
    out.sort_by_key(|t| (t.event_ns, t.received_ns));
    out
}

/// Mid prices on a regular grid; `NaN` where no fresh, clock-valid book was available.
#[derive(Clone, Debug)]
pub struct MidGrid {
    pub start_ns: i64,
    pub step_ns: i64,
    pub mid: Vec<f64>,
}

impl MidGrid {
    /// Mid at an exact grid time; `NaN` off the grid.
    pub fn at(&self, t_ns: i64) -> f64 {
        let offset = t_ns - self.start_ns;
        if offset < 0 || offset % self.step_ns != 0 {
            return f64::NAN;
        }
        self.mid.get((offset / self.step_ns) as usize).copied().unwrap_or(f64::NAN)
    }
}

/// Grid over `[start, end]` (both inclusive). Each point takes the last quote that became
/// available strictly before it, and keeps it only if that quote is fresh and clock-valid.
pub fn mid_grid(quotes: &[Quote], start_ns: i64, end_ns: i64, step_ns: i64) -> MidGrid {
    let mut order: Vec<&Quote> = quotes.iter().collect();
    order.sort_by_key(|q| q.available_ns);
    let points = if end_ns >= start_ns { (end_ns - start_ns) / step_ns + 1 } else { 0 };
    let mut mid = vec![f64::NAN; points as usize];
    let mut next = 0;
    for (i, slot) in mid.iter_mut().enumerate() {
        let t = start_ns + i as i64 * step_ns;
        while next < order.len() && order[next].available_ns < t {
            next += 1;
        }
        if next > 0 {
            let q = order[next - 1];
            if t - q.available_ns <= MAX_AGE && (0..=MAX_AGE).contains(&(t - q.event_ns)) && q.clock_valid {
                *slot = q.mid;
            }
        }
    }
    MidGrid { start_ns, step_ns, mid }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn quote(event_s: f64, received_s: f64, mid: f64) -> Quote {
        let (event_ns, received_ns) = ((event_s * 1e9) as i64, (received_s * 1e9) as i64);
        Quote { event_ns, received_ns, available_ns: event_ns.max(received_ns), clock_valid: true, mid, spread: 0.0 }
    }

    #[test]
    fn grid_is_causal_and_fresh() {
        // A book received exactly at a grid time is not yet usable there; one older than 2 s is stale.
        let quotes = [quote(0.4, 0.5, 100.0), quote(2.9, 3.0, 101.0)];
        let grid = mid_grid(&quotes, 0, 6 * SECOND, SECOND);
        let seen: Vec<bool> = grid.mid.iter().map(|m| !m.is_nan()).collect();
        assert_eq!(seen, [false, true, true, false, true, false, false]);
        assert_eq!((grid.at(SECOND), grid.at(3 * SECOND).is_nan(), grid.at(4 * SECOND)), (100.0, true, 101.0));
    }

    #[test]
    fn clock_rules() {
        assert_eq!(clocks(Some(1_000), 1_500_000_000), (1_000_000_000, 1_500_000_000, true));
        assert!(!clocks(Some(3_000), 1_500_000_000).2); // venue time 1.5 s ahead of receipt
        assert_eq!(clocks(None, 7), (7, 7, false));
    }
}
