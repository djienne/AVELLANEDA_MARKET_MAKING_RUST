//! Maker screen: which perps give a fee-net fill value above zero? (Port of
//! `market_screen_v2_20261108/screen.py`.)
//!
//! Per perp, UTC day and 15-s window (order size = 50 USDC), a quote at distance d from the
//! window-start mid fills when public prints crossed d at full size. Its value per unit at
//! horizon H, in bp of mid, is the model's fill value with an H-second markout:
//!
//! ```text
//! v(d, H) = d + sign * (mid(t + H) - mid(t)) - maker_fee        (sign = +1 bid, -1 ask)
//! ```
//!
//! One position at a time: crossings are thinned to the first per side in each 30 minutes.
//! Standard errors are clustered by day. Selection picks each side's (d, H) by its lower
//! bound; the holdout reports only that pick.
//! Ceiling: public prints, not our queue position; exit fills are not tied to entries.
use std::fmt::Write;

use anyhow::{bail, ensure, Context, Result};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::calib::day::median;
use crate::calib::grid::{MidGrid, TradeObs};
use crate::calib::windows::window_depths;
use crate::data::hub::Hub;
use crate::hl::rules::{round_decimals, tick_size};
use crate::store::obs::ObsStore;
use crate::time::{format_iso, DAY, SECOND};

pub const STAKE: f64 = 50.0;
const MIN_FILLS: usize = 20;
const HOLD_SECONDS: i64 = 1800;
const WINDOW_SECONDS: i64 = 15;
pub const DELTAS_BP: [f64; 9] = [3.0, 5.0, 8.0, 12.0, 20.0, 30.0, 50.0, 80.0, 120.0];
pub const HORIZONS: [i64; 3] = [15, 60, 300];
const BLOCKS: [&str; 2] = ["selection", "holdout"];
/// One-sided 95 % normal quantile.
const Z95: f64 = 1.645;
/// Crossings per day the model needs at a distance before it may quote there: its markout
/// is supported only where a 24-h window holds at least 20 observations.
pub const SUPPORT_PER_DAY: f64 = 20.0;

#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct Row {
    pub side: String,
    pub d_bp: f64,
    pub touch: bool,
    pub horizon_s: i64,
    pub block: String,
    pub mean_bp: f64,
    pub se_bp: f64,
    pub fills: usize,
    pub fills_per_day: f64,
    /// Windows per day that crossed d, before thinning: what the estimator would see.
    #[serde(default)]
    pub crossings_per_day: f64,
}

#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
pub struct Days {
    pub selection: usize,
    pub holdout: usize,
}

#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct MarketScreen {
    pub coin: String,
    /// Median half-spread, bp of mid.
    pub touch_bp: f64,
    pub tick_bp: f64,
    pub maker_fee_bp: f64,
    pub windows: usize,
    pub days: Days,
    pub rows: Vec<Row>,
    /// Days that could not be used, with the reason. They are absent, not zero activity.
    #[serde(default)]
    pub skipped: Vec<String>,
}

/// Accepted windows of every usable day, concatenated in time order.
#[derive(Default)]
struct Sample {
    second: Vec<i64>,
    day: Vec<usize>,
    mid: Vec<f64>,
    depth: [Vec<f64>; 2],
    moves: [Vec<f64>; 3],
}

/// Mean with a day-clustered standard error: fills within a day are not independent.
fn clustered(values: &[f64], days: &[usize]) -> (f64, f64, usize) {
    let mut groups: Vec<(usize, f64, f64)> = Vec::new();
    for (&value, &day) in values.iter().zip(days) {
        match groups.last_mut() {
            Some(group) if group.0 == day => { group.1 += value; group.2 += 1.0; }
            _ => groups.push((day, value, 1.0)),
        }
    }
    let n = values.len() as f64;
    let mean = groups.iter().map(|g| g.1).sum::<f64>() / n;
    let k = groups.len() as f64;
    let spread = groups.iter().map(|g| (g.1 - mean * g.2).powi(2)).sum::<f64>();
    let se = if groups.len() > 1 { (k / (k - 1.0) * spread).sqrt() / n } else { f64::NAN };
    (mean, se, values.len())
}

/// Screen one market over `days` (UTC midnights); days before `split_ns` are selection days.
/// Days are reduced to their windows one at a time, so memory is one day per thread.
/// The quote distances (the touch, and the tick that separates them) come from the
/// selection days' median spread and price, so the holdout defines nothing.
/// `reference_grid` takes them from all days instead, as the saved Python screen did.
pub fn screen(store: &ObsStore, hub: &Hub, coin: &str, days: &[i64], split_ns: i64, reference_grid: bool) -> Result<MarketScreen> {
    // Precision as of the last usable day (a cached day is read twice; that is cheap).
    let Some(market) = days.iter().rev().find_map(|&day| store.day(hub, coin, day).ok().flatten()).map(|obs| obs.market) else { bail!("No usable day") };
    let unit = 10f64.powf(-f64::from(market.sz_decimals));
    let label = |day: i64| format_iso(day)[..10].to_string();
    let reduced: Vec<_> = days.par_iter().map(|&day| {
        let obs = store.day(hub, coin, day).and_then(|obs| obs.context("No published books or trades in the day"))
            .map_err(|e| format!("{}: {e:#}", label(day)))?;
        let end = day + DAY;
        let quantity = round_decimals((STAKE / obs.median_mid / unit).floor().max(1.0) * unit, market.sz_decimals);
        let grid = MidGrid { start_ns: day, step_ns: SECOND, mid: obs.mid };
        let trades: Vec<TradeObs> = obs.trades.into_iter().filter(|t| t.event_ns.max(t.received_ns) <= end).collect();
        let windows = window_depths(&grid, &trades, day, end, quantity, WINDOW_SECONDS).map_err(|e| format!("{}: {e:#}", label(day))).map(|w| {
            let moves = HORIZONS.map(|horizon| w.start_ns.iter().zip(&w.mid).map(|(t, mid)| grid.at(t + horizon * SECOND) - mid).collect::<Vec<f64>>());
            (w, moves)
        });
        Ok::<_, String>((day, obs.median_half_spread_bp, windows))
    }).collect();
    let (mut sample, mut halves, mut observed, mut skipped) = (Sample::default(), Vec::new(), Vec::new(), Vec::new());
    for day in reduced {
        let (day_ns, half, windows) = match day {
            Ok(day) => day,
            Err(reason) => { skipped.push(reason); continue }
        };
        observed.push(day_ns);
        let (w, moves) = match windows {
            Ok(windows) => windows,
            Err(reason) => { skipped.push(reason); continue }
        };
        for (slot, moves) in sample.moves.iter_mut().zip(moves) {
            slot.extend(moves);
        }
        sample.second.extend(w.start_ns.iter().map(|t| t / SECOND));
        sample.day.extend(std::iter::repeat_n(observed.len() - 1, w.start_ns.len()));
        sample.mid.extend(&w.mid);
        sample.depth[0].extend(&w.bid_depth);
        sample.depth[1].extend(&w.ask_depth);
        if reference_grid || day_ns < split_ns {
            halves.push(half);
        }
    }
    let touch = median(halves);
    ensure!(touch.is_finite(), "No usable selection day");
    ensure!(!sample.mid.is_empty(), "No usable window");

    let selection = |row: usize| observed[sample.day[row]] < split_ns;
    let middle = median((0..sample.mid.len()).filter(|&row| reference_grid || selection(row)).map(|row| sample.mid[row]).collect());
    let fee = 1e4 * market.maker_fee;
    let tick_bp = 1e4 * tick_size(middle, market.sz_decimals)? / middle;
    let day_count = |wanted: bool| {
        let mut days: Vec<usize> = (0..sample.mid.len()).filter(|&row| selection(row) == wanted).map(|row| sample.day[row]).collect();
        days.dedup();
        days.len()
    };
    let days = Days { selection: day_count(true), holdout: day_count(false) };
    let mut rows = Vec::new();
    for (side, sign) in [("bid", 1.0), ("ask", -1.0)] {
        let depth = &sample.depth[usize::from(side == "ask")];
        let distances = std::iter::once(touch).chain(DELTAS_BP.into_iter().filter(|&d| d > touch + tick_bp / 2.0));
        for d in distances {
            for block in BLOCKS {
                let block_days = if block == "selection" { days.selection } else { days.holdout }.max(1) as f64;
                let crossed: Vec<usize> = (0..depth.len())
                    .filter(|&row| 1e4 * depth[row] / sample.mid[row] >= d - tick_bp / 4.0 && selection(row) == (block == "selection"))
                    .collect();
                // One position at a time: the first crossing, then nothing for the hold limit.
                let mut last = i64::MIN / 2;
                let fills: Vec<usize> = crossed.iter().copied()
                    .filter(|&row| (sample.second[row] - last >= HOLD_SECONDS).then(|| last = sample.second[row]).is_some())
                    .collect();
                for (moves, horizon) in sample.moves.iter().zip(HORIZONS) {
                    let seen: Vec<usize> = fills.iter().copied().filter(|&row| moves[row].is_finite()).collect();
                    if seen.len() < 2 {
                        continue;
                    }
                    let values: Vec<f64> = seen.iter().map(|&row| d + sign * 1e4 * moves[row] / sample.mid[row] - fee).collect();
                    let cluster: Vec<usize> = seen.iter().map(|&row| sample.day[row]).collect();
                    let (mean_bp, se_bp, fills) = clustered(&values, &cluster);
                    if !se_bp.is_finite() {
                        continue; // one day cannot measure day-to-day dependence
                    }
                    rows.push(Row { side: side.into(), d_bp: round_decimals(d, 3), touch: d == touch, horizon_s: horizon,
                                    block: block.into(), mean_bp, se_bp, fills, fills_per_day: fills as f64 / block_days,
                                    crossings_per_day: crossed.len() as f64 / block_days });
                }
            }
        }
    }
    Ok(MarketScreen { coin: coin.into(), touch_bp: touch, tick_bp, maker_fee_bp: fee, windows: sample.mid.len(), days, rows, skipped })
}

/// One side's chosen cell: the best selection lower bound, then that same cell's holdout.
#[derive(Serialize, Clone, Debug)]
pub struct SidePick {
    pub d_bp: f64,
    pub horizon_s: i64,
    pub selection_bp: f64,
    pub selection_se: f64,
    pub crossings_per_day: f64,
    pub holdout_bp: Option<f64>,
    pub holdout_se: Option<f64>,
}

/// A market's chosen bid and ask cells. Their sum is not a tradable round trip (the sides
/// are picked apart and exits are not tied to entries): it ranks markets, nothing more.
#[derive(Serialize, Clone, Debug)]
pub struct Pick {
    pub coin: String,
    pub touch_bp: f64,
    pub tick_bp: f64,
    pub selection_days: usize,
    pub holdout_days: usize,
    pub bid: SidePick,
    pub ask: SidePick,
    pub selection_round_trip_bp: f64,
    pub selection_lower_bound_bp: f64,
    pub holdout_round_trip_bp: Option<f64>,
}

/// Choose on selection days only, among cells with at least `MIN_FILLS` fills and
/// `min_crossings` crossings per day (`SUPPORT_PER_DAY` = where the model can quote).
pub fn pick(result: &MarketScreen, min_crossings: f64) -> Option<Pick> {
    let side = |name: &str| {
        let best = result.rows.iter()
            .filter(|r| r.side == name && r.block == "selection" && r.fills >= MIN_FILLS && r.crossings_per_day >= min_crossings)
            .max_by(|a, b| (a.mean_bp - Z95 * a.se_bp).total_cmp(&(b.mean_bp - Z95 * b.se_bp)))?;
        let hold = holdout(result, best);
        Some(SidePick { d_bp: best.d_bp, horizon_s: best.horizon_s, selection_bp: best.mean_bp, selection_se: best.se_bp,
                        crossings_per_day: best.crossings_per_day, holdout_bp: hold.map(|h| h.mean_bp), holdout_se: hold.map(|h| h.se_bp) })
    };
    let (bid, ask) = (side("bid")?, side("ask")?);
    let selection_round_trip_bp = bid.selection_bp + ask.selection_bp;
    Some(Pick { coin: result.coin.clone(), touch_bp: result.touch_bp, tick_bp: result.tick_bp,
                selection_days: result.days.selection, holdout_days: result.days.holdout,
                selection_round_trip_bp, selection_lower_bound_bp: selection_round_trip_bp - Z95 * bid.selection_se.hypot(ask.selection_se),
                holdout_round_trip_bp: bid.holdout_bp.zip(ask.holdout_bp).map(|(b, a)| b + a), bid, ask })
}

fn holdout<'a>(market: &'a MarketScreen, cell: &Row) -> Option<&'a Row> {
    market.rows.iter().find(|r| r.block == "holdout" && r.side == cell.side && r.d_bp == cell.d_bp && r.horizon_s == cell.horizon_s)
}

/// Upper-tail normal quantile: `P(Z > z) = p` (Acklam's rational approximation, relative
/// error below 1.2e-9).
pub fn normal_isf(p: f64) -> f64 {
    const A: [f64; 6] = [-3.969683028665376e+01, 2.209460984245205e+02, -2.759285104469687e+02, 1.383577518672690e+02, -3.066479806614716e+01, 2.506628277459239e+00];
    const B: [f64; 5] = [-5.447609879822406e+01, 1.615858368580409e+02, -1.556989798598866e+02, 6.680131188771972e+01, -1.328068155288572e+01];
    const C: [f64; 6] = [-7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e+00, -2.549732539343734e+00, 4.374664141464968e+00, 2.938163982698783e+00];
    const D: [f64; 4] = [7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e+00, 3.754408661907416e+00];
    let horner = |c: &[f64], x: f64| c.iter().fold(0.0, |acc, k| acc * x + k);
    if p > 0.5 {
        return -normal_isf(1.0 - p);
    }
    if p < 0.02425 {
        let q = (-2.0 * p.ln()).sqrt();
        return -horner(&C, q) / (horner(&D, q) * q + 1.0);
    }
    let (q, r) = (p - 0.5, (p - 0.5) * (p - 0.5));
    -horner(&A, r) * q / (horner(&B, r) * r + 1.0)
}

/// Text report: fill value against distance across markets, the multiplicity of the search,
/// the strongest single cells, and the per-market picks the model can reach.
pub fn summary(markets: &[&MarketScreen]) -> String {
    let mut out = String::new();
    for horizon in [15, 300] {
        let _ = writeln!(out, "Selection fill value by quote distance, H = {horizon} s (median over markets with >= {MIN_FILLS} thinned fills)");
        let _ = writeln!(out, "{:<4} {:>6} {:>8} {:>10} {:>8} {:>10}", "side", "d bp", "markets", "median bp", "share>0", "fills/day");
        for side in ["bid", "ask"] {
            for distance in std::iter::once(None).chain(DELTAS_BP.map(Some)) {
                let cells: Vec<&Row> = markets.iter().flat_map(|m| &m.rows)
                    .filter(|r| r.side == side && r.block == "selection" && r.horizon_s == horizon && r.fills >= MIN_FILLS
                                && distance.map_or(r.touch, |d| !r.touch && r.d_bp == d))
                    .collect();
                if !cells.is_empty() {
                    let positive = cells.iter().filter(|r| r.mean_bp > 0.0).count() as f64 / cells.len() as f64;
                    let _ = writeln!(out, "{side:<4} {:>6} {:>8} {:>10.2} {:>8.2} {:>10.1}", distance.map_or("touch".to_string(), |d| format!("{d:.0}")),
                                     cells.len(), median(cells.iter().map(|r| r.mean_bp).collect()), positive,
                                     median(cells.iter().map(|r| r.fills_per_day).collect()));
                }
            }
        }
        out.push('\n');
    }

    let mut cells: Vec<(&MarketScreen, &Row)> = markets.iter().flat_map(|m| m.rows.iter().map(move |r| (*m, r)))
        .filter(|(_, r)| r.block == "selection" && r.fills >= MIN_FILLS).collect();
    if cells.is_empty() {
        return out;
    }
    let z = normal_isf(0.05 / cells.len() as f64);
    let _ = writeln!(out, "Cells tested on selection days (market x d x H, >= {MIN_FILLS} thinned fills); LB = one-sided 95% lower bound");
    for side in ["bid", "ask", "both"] {
        let family: Vec<&Row> = cells.iter().map(|(_, r)| *r).filter(|r| side == "both" || r.side == side).collect();
        let bonferroni = normal_isf(0.05 / family.len().max(1) as f64);
        let count = |z: f64| family.iter().filter(|r| r.mean_bp - z * r.se_bp > 0.0).count();
        let _ = writeln!(out, "  {side:<4} {:>5} cells: mean > 0 in {}, LB > 0 in {} (about {:.0} expected with no edge anywhere), Bonferroni (z = {bonferroni:.2}) LB > 0 in {}",
                         family.len(), count(0.0), count(Z95), 0.05 * family.len() as f64, count(bonferroni));
    }
    cells.sort_by(|a, b| (b.1.mean_bp - z * b.1.se_bp).total_cmp(&(a.1.mean_bp - z * a.1.se_bp)));
    let _ = writeln!(out, "\nStrongest single cells by Bonferroni lower bound (selection days; holdout shown, never used to choose)");
    let _ = writeln!(out, "{:<10} {:<4} {:>6} {:>4} {:>9} {:>7} {:>9} {:>9} {:>9} {:>9}", "coin", "side", "d bp", "H s", "sel bp", "se", "Bonf LB", "fills/d", "cross/d", "hold bp");
    for (market, r) in cells.iter().take(15) {
        let _ = writeln!(out, "{:<10} {:<4} {:>6.1} {:>4} {:>9.2} {:>7.2} {:>9.2} {:>9.1} {:>9.1} {:>9}", market.coin, r.side, r.d_bp, r.horizon_s, r.mean_bp, r.se_bp,
                         r.mean_bp - z * r.se_bp, r.fills_per_day, r.crossings_per_day, holdout(market, r).map_or("-".to_string(), |h| format!("{:.2}", h.mean_bp)));
    }

    let mut picks: Vec<Pick> = markets.iter().filter_map(|m| pick(m, SUPPORT_PER_DAY)).collect();
    picks.sort_by(|a, b| b.selection_lower_bound_bp.total_cmp(&a.selection_lower_bound_bp));
    let _ = writeln!(out, "\nMarkets by the best bid + ask the model can reach (>= {SUPPORT_PER_DAY} crossings/day), chosen on selection days");
    let _ = writeln!(out, "bp of mid per bid fill + ask fill after the maker fee; not a tradable round trip");
    let _ = writeln!(out, "{:<10} {:>7} {:>6} {:>9} {:>9} {:>9}  {:>14} {:>14}", "coin", "touch", "tick", "sel", "sel LB", "holdout", "bid d/H/cross", "ask d/H/cross");
    for p in picks.iter().take(30) {
        let side = |s: &SidePick| format!("{:.1}/{}/{:.0}", s.d_bp, s.horizon_s, s.crossings_per_day);
        let _ = writeln!(out, "{:<10} {:>7.2} {:>6.2} {:>9.2} {:>9.2} {:>9}  {:>14} {:>14}", p.coin, p.touch_bp, p.tick_bp, p.selection_round_trip_bp,
                         p.selection_lower_bound_bp, p.holdout_round_trip_bp.map_or("-".to_string(), |v| format!("{v:.2}")), side(&p.bid), side(&p.ask));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn clustered_error_counts_days_not_fills() {
        // Two days with means 1 and 3: the mean is 2, and the error comes from the 2 days.
        let (mean, se, n) = clustered(&[1.0, 1.0, 3.0, 3.0], &[0, 0, 1, 1]);
        assert_eq!((mean, n), (2.0, 4));
        assert!((se - 1.0).abs() < 1e-15, "{se}"); // sqrt(2/1 * (2^2 + 2^2)) / 4
        assert!(clustered(&[1.0, 2.0], &[0, 0]).1.is_nan()); // a single day has no clustered error
    }

    #[test]
    fn normal_quantiles() {
        for (p, z) in [(0.05, 1.644_853_627), (0.05 / 2244.0, 4.082_450_635), (0.5, 0.0), (0.975, -1.959_963_985), (1e-9, 5.997_807_015)] {
            assert!((normal_isf(p) - z).abs() < 1e-4, "{p}: {}", normal_isf(p));
        }
    }
}
