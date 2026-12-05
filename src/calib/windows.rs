//! Quote-exposure windows: one observation per complete window (ported from
//! `intensity.window_depths`).
//!
//! For each complete window the depth is the deepest quote that enough recorded volume
//! crossed to fill the intended quantity, measured from the mid at the window start.
//! Fragmented prints therefore do not create extra observations. Windows with a missing
//! one-second mid or a clock-rejected print are excluded: unknown activity is never a
//! zero-crossing observation.
use anyhow::{ensure, Result};

use super::grid::{MidGrid, TradeObs};
use crate::time::{ceil_to, floor_to, SECOND};

#[derive(Clone, Debug, Default)]
pub struct Windows {
    pub start_ns: Vec<i64>,
    /// Mid at the window start (USDC per base unit).
    pub mid: Vec<f64>,
    /// Deepest full-quantity crossing below / above that mid, in price units; 0 if none.
    pub bid_depth: Vec<f64>,
    pub ask_depth: Vec<f64>,
    /// Mid change to the next window start; `NaN` when that mid is unobserved.
    pub mid_move: Vec<f64>,
    /// Accepted windows over all windows in the interval.
    pub coverage: f64,
}

/// `grid` must be the one-second mid grid over `[ceil(start), floor(end)]` (multiples of
/// `seconds`). `trades` are the trades available at the estimation cutoff.
pub fn window_depths(grid: &MidGrid, trades: &[TradeObs], start_ns: i64, end_ns: i64,
                     quantity: f64, seconds: i64) -> Result<Windows> {
    ensure!(quantity > 0.0, "Positive order quantity required");
    let width = seconds * SECOND;
    let (start, end) = (ceil_to(start_ns, width), floor_to(end_ns, width));
    let total = ((end - start) / width).max(0) as usize;
    let index = |t_ns: i64| (t_ns >= start && t_ns < end).then(|| ((t_ns - start) / width) as usize);

    let mut accepted: Vec<bool> = (0..total).map(|i| {
        let t = start + i as i64 * width;
        (0..seconds).all(|s| !grid.at(t + s * SECOND).is_nan())
    }).collect();
    for trade in trades.iter().filter(|t| !t.clock_valid) {
        for t_ns in [trade.event_ns, trade.received_ns] {
            if let Some(i) = index(t_ns) {
                accepted[i] = false;
            }
        }
    }

    // Row of each accepted window, then its two depths from the prints inside it.
    let mut out = Windows { coverage: 0.0, ..Windows::default() };
    let mut row = vec![usize::MAX; total];
    for i in (0..total).filter(|&i| accepted[i]) {
        let t = start + i as i64 * width;
        row[i] = out.start_ns.len();
        out.start_ns.push(t);
        out.mid.push(grid.at(t));
        out.mid_move.push(grid.at(t + width) - grid.at(t));
    }
    out.bid_depth = vec![0.0; out.start_ns.len()];
    out.ask_depth = vec![0.0; out.start_ns.len()];
    out.coverage = out.start_ns.len() as f64 / total.max(1) as f64;

    let (mut sells, mut buys): (Vec<(f64, f64)>, Vec<(f64, f64)>) = (Vec::new(), Vec::new());
    let mut current = usize::MAX;
    let mut flush = |window: usize, sells: &mut Vec<(f64, f64)>, buys: &mut Vec<(f64, f64)>| {
        if window != usize::MAX {
            if let Some(depth) = crossed_depth(sells, quantity) {
                out.bid_depth[row[window]] = depth;
            }
            if let Some(depth) = crossed_depth(buys, quantity) {
                out.ask_depth[row[window]] = depth;
            }
        }
        sells.clear();
        buys.clear();
    };
    for trade in trades.iter().filter(|t| t.clock_valid) {
        let Some(i) = index(trade.event_ns).filter(|&i| row[i] != usize::MAX) else { continue };
        if i != current {
            flush(current, &mut sells, &mut buys);
            current = i;
        }
        let mid = grid.at(start + i as i64 * width);
        // A sell aggressor trades down into bids, a buy aggressor up into asks.
        if trade.buy { buys.push((trade.px - mid, trade.sz)) } else { sells.push((mid - trade.px, trade.sz)) }
    }
    flush(current, &mut sells, &mut buys);
    Ok(out)
}

/// Deepest distance at which cumulative volume, taken deepest first, reaches `quantity`.
fn crossed_depth(prints: &mut [(f64, f64)], quantity: f64) -> Option<f64> {
    prints.sort_by(|a, b| b.0.total_cmp(&a.0));
    let mut volume = 0.0;
    for &(depth, size) in prints.iter() {
        volume += size;
        if volume >= quantity {
            return Some(depth.max(0.0));
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn depth_needs_full_quantity() {
        // 3 units trade 0.3 deep and 2 units 0.1 deep: a 4-unit order is filled only at 0.1.
        let mut prints = vec![(0.1, 2.0), (0.3, 3.0)];
        assert_eq!(crossed_depth(&mut prints.clone(), 3.0), Some(0.3));
        assert_eq!(crossed_depth(&mut prints.clone(), 4.0), Some(0.1));
        assert_eq!(crossed_depth(&mut prints, 6.0), None);
    }

    #[test]
    fn incomplete_or_uncertain_windows_are_dropped() {
        // Three 15-s windows; the mid is missing for one second of the second window.
        let mut mid = vec![100.0; 46];
        mid[20] = f64::NAN;
        let grid = MidGrid { start_ns: 0, step_ns: SECOND, mid };
        let trade = |second: i64, clock_valid, buy, px, sz| TradeObs {
            event_ns: second * SECOND, received_ns: second * SECOND, clock_valid, buy, px, sz };
        let trades = [trade(3, true, false, 99.5, 5.0), trade(4, true, true, 100.2, 5.0), trade(33, true, false, 99.0, 0.5)];
        let w = window_depths(&grid, &trades, 0, 45 * SECOND, 1.0, 15).unwrap();
        assert_eq!(w.start_ns, [0, 30 * SECOND]);
        assert_eq!((w.bid_depth[0], w.ask_depth[0]), (0.5, 0.20000000000000284));
        assert_eq!(w.bid_depth[1], 0.0); // 0.5 units cannot fill a 1-unit order
        assert!((w.coverage - 2.0 / 3.0).abs() < 1e-15);
        assert_eq!(w.mid_move, [0.0, 0.0]);
        // A clock-rejected print makes its window unknown, not a zero-crossing observation.
        let trades = [trade(31, false, false, 99.0, 9.0)];
        assert_eq!(window_depths(&grid, &trades, 0, 45 * SECOND, 1.0, 15).unwrap().start_ns, [0]);
    }
}
