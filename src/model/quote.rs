//! The expected-wealth quoting model (port of `quote_model.py`): what a quote at a given
//! distance is worth, and the inputs of the recursion in `two_sided.rs` that chooses one.
//! Quantities are base units; wealth is USDC.
//!
//! ```text
//! p(delta)   = 1 - exp(-A exp(-k delta) 15 s)       fill probability of a quote at distance delta
//! occ(delta) = expected share of the 15 s the quote is still unfilled
//! fill value = q (delta + m(delta)) - maker fee     m = measured post-fill move (markout)
//! risk       = 1/2 gamma q^2 Var[price change over the step]                         (USDC)
//! ```
//!
//! The reference mid and the arrival coefficients are frozen over the horizon; the variance
//! evolves. Fill probabilities are a public-data proxy, not a queue model.
use anyhow::{bail, ensure, Context, Result};
use serde::{Deserialize, Serialize};

use crate::calib::grid::MAX_AGE;
use crate::calib::intensity::{linspace, Intensity};
use crate::calib::params::{Params, HORIZON, STEP};
use crate::data::hub::Book;
use crate::hl::rules::{round_decimals, round_price, tick_size};
use crate::time::SECOND;

/// Notional cap of one position, USDC.
pub const STAKE: f64 = 50.0;
/// Published 60-min variance curves are continued at their final increment up to here.
/// Exact for the EWMA forecast, whose increments are constant.
pub const FORECAST_SECONDS: usize = 5400;
/// Widest quote considered, as a fraction of mid.
const MAX_DISTANCE: f64 = 0.019;
/// Candidate prices per side. Ceiling: wider fits are sampled, not enumerated; raise it
/// only with a grid-convergence check.
const MAX_CANDIDATES: usize = 512;

/// What a grid cell may change about the policy.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct Policy {
    /// Risk aversion, 1/USDC.
    pub gamma_usdc: f64,
    pub planning_seconds: i64,
    /// Price the measured post-fill move into fill values. Off = classic Avellaneda–Stoikov.
    pub markout: bool,
    /// After a round trip, entries wait for the next multiple of this many seconds.
    pub lock_seconds: i64,
    pub stake: f64,
}

impl Default for Policy {
    fn default() -> Self {
        Self { gamma_usdc: crate::calib::params::GAMMA_USDC, planning_seconds: HORIZON, markout: true, lock_seconds: 900, stake: STAKE }
    }
}

/// Mid of a book that is fresh at `now_ns`: neither clock more than 2 s old or 1 s ahead.
pub fn validate_book(book: &Book, now_ns: i64) -> Result<f64> {
    let event = book.exchange_ms.context("Invalid book timestamp")? * 1_000_000;
    ensure!([event, book.received_ns].iter().all(|clock| (-SECOND..=MAX_AGE).contains(&(now_ns - clock))), "Stale/future order book");
    for (side, sign) in [(&book.bids, -1.0), (&book.asks, 1.0)] {
        ensure!(side.n > 0, "Empty order book");
        ensure!((0..side.n).all(|i| side.px[i].is_finite() && side.sz[i].is_finite() && side.px[i] > 0.0 && side.sz[i] > 0.0), "Invalid order book");
        ensure!((1..side.n).all(|i| sign * (side.px[i] - side.px[i - 1]) >= 0.0), "Unsorted order book");
    }
    ensure!(book.bids.px[0] < book.asks.px[0], "Crossed order book");
    Ok((book.bids.px[0] + book.asks.px[0]) / 2.0)
}

/// Proceeds after the fee, and the limit price, of selling `quantity` into the visible bids.
pub fn liquidation(book: &Book, quantity: f64, fee: f64) -> Result<(f64, f64)> {
    let (mut remaining, mut gross) = (quantity, 0.0);
    for i in 0..book.bids.n {
        let fill = book.bids.sz[i].min(remaining);
        gross += fill * book.bids.px[i];
        remaining -= fill;
        if remaining < 1e-12 {
            return Ok((gross * (1.0 - fee), book.bids.px[i]));
        }
    }
    bail!("Insufficient visible liquidation depth")
}

/// Candidate quote prices, ascending: on the tick grid, from the touch (or the nearest
/// supported distance) out to the widest supported distance.
pub(crate) fn candidates(mid: f64, touch: f64, model: &Intensity, sz_decimals: u32, buy: bool) -> Result<Vec<f64>> {
    let tick = tick_size(mid, sz_decimals)?;
    let lower = model.min_delta.max((mid - touch).abs());
    let upper = model.max_delta.min(MAX_DISTANCE * mid);
    let n = ((upper - lower) / tick).floor() as i64 + 1;
    if n <= 0 {
        return Ok(Vec::new());
    }
    let mut prices = Vec::new();
    for offset in linspace(0.0, (n - 1) as f64, (n as usize).min(MAX_CANDIDATES)) {
        let price = round_price(mid + if buy { -1.0 } else { 1.0 } * (lower + offset.trunc() * tick), sz_decimals, buy)?;
        let distance = (price - mid).abs();
        if distance >= model.min_delta - 1e-10 && distance <= upper + 1e-10 && price > 0.0 {
            prices.push(price);
        }
    }
    prices.sort_by(f64::total_cmp);
    prices.dedup();
    Ok(prices)
}

/// Per candidate: probability of a fill within one step, and the expected share of the
/// step the quote stays unfilled given the exponential arrival.
pub(crate) fn arrival(prices: &[f64], mid: f64, model: &Intensity) -> (Vec<f64>, Vec<f64>) {
    prices.iter().map(|price| {
        let rate = model.a * (-model.k * (price - mid).abs()).exp();
        let probability = -(-rate * STEP as f64).exp_m1();
        (probability, if rate > 1e-15 { probability / (rate * STEP as f64) } else { 1.0 })
    }).unzip()
}

/// `numpy.interp`: linear inside the grid, clamped outside.
pub fn interp(x: f64, xp: &[f64], fp: &[f64]) -> f64 {
    let last = xp.len() - 1;
    if x <= xp[0] {
        return fp[0];
    }
    if x >= xp[last] {
        return fp[last];
    }
    let j = xp.partition_point(|v| *v <= x) - 1;
    (fp[j + 1] - fp[j]) / (xp[j + 1] - xp[j]) * (x - xp[j]) + fp[j]
}

/// Size of one position: the stake at the best bid, rounded down to the lot. `None` when
/// it is below the venue's minimum.
pub(crate) fn target_size(p: &Params, policy: &Policy, book: &Book, mid: f64) -> Option<f64> {
    let (decimals, market) = (p.market.sz_decimals, &p.market);
    let unit = 10f64.powf(-f64::from(decimals));
    let target = ((policy.stake / book.bids.px[0] / unit + 1e-9).floor() * unit).min(p.quantity);
    (target >= market.min_amount && target * mid >= market.min_notional).then(|| round_decimals(target, decimals))
}

/// Variance of the price change over each planning step (USDC^2 per base unit^2), from
/// the cumulative forecast read at its current age.
pub(crate) fn step_variance(p: &Params, policy: &Policy, now_ns: i64, mid: f64) -> Result<Vec<f64>> {
    let mut curve = p.volatility.cumulative_log_variance.clone();
    let last = *curve.last().context("Empty variance forecast")?;
    let increment = last - curve[curve.len().saturating_sub(2)];
    curve.extend((0..(FORECAST_SECONDS / 5 + 1).saturating_sub(curve.len())).map(|i| last + increment * (i + 1) as f64));
    let x: Vec<f64> = (0..curve.len()).map(|i| (i * 5) as f64).collect();
    let age = ((now_ns - p.volatility.origin) as f64 / 1e9).max(0.0);
    let steps = (policy.planning_seconds / STEP) as usize;
    ensure!(steps >= 1, "Planning horizon is shorter than one step");
    ensure!((steps as i64 * STEP) as f64 + age <= x[x.len() - 1] + 1e-6, "Planning horizon exceeds published variance forecast");
    let cumulative: Vec<f64> = (0..=steps).map(|i| interp((i as i64 * STEP) as f64 + age, &x, &curve)).collect();
    Ok(cumulative.windows(2).map(|w| (w[1] - w[0]) * (mid * mid)).collect())
}

/// Risk ratio: the model's risk penalty for holding the position over the planning horizon,
/// in units of one maker fee on that position. Dimensionless.
///
/// ```text
/// rho = (1/2 gamma q^2 sigma_P^2 T) / (f_maker q P) = gamma q P V(T) / (2 f_maker)
/// ```
///
/// with V(T) the forecast log-return variance over T. Far below 1 the risk term cannot
/// change a decision; of order 1 it competes with the fee.
pub fn risk_ratio(gamma_usdc: f64, quantity: f64, mid: f64, log_variance: f64, maker_fee: f64) -> f64 {
    gamma_usdc * quantity * mid * log_variance / (2.0 * maker_fee)
}

/// The gamma (1/USDC) that gives the risk ratio `rho`.
pub fn gamma_for(rho: f64, quantity: f64, mid: f64, log_variance: f64, maker_fee: f64) -> f64 {
    2.0 * rho * maker_fee / (quantity * mid * log_variance)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn risk_ratio_inverts() {
        // PAXG at sigma_daily 0.2 %: 30 min of log variance is 4e-6 / 48. At gamma 2 the risk
        // penalty on a 44-USDC position is about 3 % of one maker fee.
        let (quantity, mid, variance, fee) = (0.012, 3650.0, 4e-6 / 48.0, 0.00015);
        let rho = risk_ratio(2.0, quantity, mid, variance, fee);
        assert!((rho - 0.0243).abs() < 1e-3, "{rho}");
        assert!((risk_ratio(gamma_for(0.5, quantity, mid, variance, fee), quantity, mid, variance, fee) - 0.5).abs() < 1e-12);
    }

    #[test]
    fn interp_matches_numpy() {
        let (x, y) = ([1.0, 2.0, 4.0], [10.0, 20.0, 0.0]);
        assert_eq!([0.0, 1.0, 1.5, 2.0, 3.0, 4.0, 9.0].map(|v| interp(v, &x, &y)), [10.0, 10.0, 15.0, 20.0, 10.0, 0.0, 0.0]);
    }
}
