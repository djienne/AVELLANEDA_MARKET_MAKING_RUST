//! Constrained flat/long expected-wealth policy (port of `quote_model.py`).
//! Quantities are base units; wealth is USDC.
//!
//! Every 15 s the account is flat or long one position. Backward dynamic programming over
//! the planning horizon chooses between waiting, one passive quote and (when long) selling
//! into the visible bids:
//!
//! ```text
//! flat[i]    = max(flat[i+1],  max_b  p_b (bid value + held[i+1]) + (1 - p_b) flat[i+1] - risk (1 - occ_b))
//! held[i]    = max(-liquidation cost + flat[unlock],  held[i+1] - risk,
//!                  max_a  p_a (ask value + flat[unlock]) + (1 - p_a) held[i+1] - risk occ_a)
//! risk       = 1/2 gamma q^2 Var[price change over the step]                         (USDC)
//! p(delta)   = 1 - exp(-A exp(-k delta) 15 s)       fill probability of a quote at distance delta
//! fill value = q (delta + m(delta)) - maker fee     m = measured post-fill move (markout)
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

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Action {
    Wait,
    Buy,
    Sell,
    Liquidate,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Decision {
    pub action: Action,
    pub price: Option<f64>,
    pub quantity: f64,
    /// Expected wealth change of the chosen plan, USDC.
    pub value: f64,
    pub reason: String,
}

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

struct Problem<'a> {
    bid_value: &'a [f64],
    /// Per held quantity, per ask candidate.
    ask_value: &'a [Vec<f64>],
    /// Fill probability and unfilled share of the step, per bid and per ask candidate.
    pb: &'a [f64],
    ob: &'a [f64],
    pa: &'a [f64],
    oa: &'a [f64],
    /// Variance of the price change over each step, USDC^2 per base unit^2.
    variance: &'a [f64],
    /// The entry size, then the size actually held (if any).
    quantities: &'a [f64],
    /// Cost of selling each quantity into the visible bids now, against mid.
    costs: &'a [f64],
    gamma: f64,
    mid: f64,
    funding_rate: f64,
    /// Decision time, seconds since the epoch.
    base: f64,
    /// Steps until the held position must be liquidated.
    remaining_steps: usize,
    lock_seconds: f64,
}

/// Backward recursion; returns (choice at step 0, its value). Choices when holding:
/// 0 liquidate, 1 wait, k + 2 ask candidate k; when flat: 0 wait, k + 1 bid candidate k.
/// Strict comparisons keep the first candidate on ties. The arithmetic order follows the
/// reference kernel term by term, so results agree to rounding.
fn solve(p: &Problem) -> (usize, f64) {
    let (n, m, step) = (p.variance.len(), p.quantities.len(), STEP as f64);
    let mut flat = vec![0.0; n + 1];
    let mut held: Vec<Vec<f64>> = p.costs.iter().map(|cost| { let mut v = vec![0.0; n + 1]; v[n] = -cost; v }).collect();
    let (mut chosen, mut value) = (0, 0.0);
    for i in (0..n).rev() {
        let (now, next) = (p.base + i as f64 * step, p.base + (i + 1) as f64 * step);
        let unlock = |at: f64| {
            let open = ((at / p.lock_seconds).floor() + 1.0) * p.lock_seconds;
            n.min((i + 1).max(((open - p.base) / step).ceil() as usize))
        };
        let (unlock_now, unlock_fill) = (unlock(now), unlock(next));
        let funding_due = (next / 3600.0).floor() > (now / 3600.0).floor();
        for j in 0..m {
            let q = p.quantities[j];
            let risk = 0.5 * p.gamma * (q * q) * p.variance[i];
            let funding = if funding_due { q * p.mid * p.funding_rate } else { 0.0 };
            let (mut best, mut pick) = (-p.costs[j] + flat[unlock_now], 0);
            // Past its holding limit the actual position can only be liquidated.
            if !(m > 1 && j == m - 1 && i >= p.remaining_steps) {
                let wait = held[j][i + 1] - risk - funding;
                if wait > best {
                    (best, pick) = (wait, 1);
                }
                for k in 0..p.pa.len() {
                    let score = p.pa[k] * (p.ask_value[j][k] + flat[unlock_fill]) + (1.0 - p.pa[k]) * held[j][i + 1]
                        - risk * p.oa[k] - funding * (1.0 - p.pa[k]);
                    if score > best {
                        (best, pick) = (score, k + 2);
                    }
                }
            }
            held[j][i] = best;
            if i == 0 && m > 1 && j == m - 1 {
                (chosen, value) = (pick, best);
            }
        }
        let (mut best, mut pick) = (flat[i + 1], 0);
        let q = p.quantities[0];
        for k in 0..p.pb.len() {
            let score = p.pb[k] * (p.bid_value[k] + held[0][i + 1]) + (1.0 - p.pb[k]) * flat[i + 1]
                - 0.5 * p.gamma * (q * q) * p.variance[i] * (1.0 - p.ob[k])
                - if funding_due { q * p.mid * p.funding_rate * p.pb[k] } else { 0.0 };
            if score > best {
                (best, pick) = (score, k + 1);
            }
        }
        flat[i] = best;
        if i == 0 && m == 1 {
            (chosen, value) = (pick, best);
        }
    }
    (chosen, value)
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

/// The decision at `now_ns` for an account holding `quantity` (0 = flat) with
/// `remaining_seconds` of its holding limit left. An unusable book or forecast is an error.
pub fn quote_decision(p: &Params, policy: &Policy, book: &Book, now_ns: i64, quantity: f64, remaining_seconds: f64) -> Result<Decision> {
    let mid = validate_book(book, now_ns)?;
    let (decimals, market) = (p.market.sz_decimals, &p.market);
    let Some(target) = target_size(p, policy, book, mid) else {
        return Ok(Decision { action: Action::Wait, price: None, quantity: 0.0, value: 0.0, reason: "minimum_size".into() });
    };
    let bid = candidates(mid, book.bids.px[0], &p.intensity.bid, decimals, true)?;
    let ask = candidates(mid, book.asks.px[0], &p.intensity.ask, decimals, false)?;
    let ((pb, ob), (pa, oa)) = (arrival(&bid, mid, &p.intensity.bid), arrival(&ask, mid, &p.intensity.ask));
    let variance = step_variance(p, policy, now_ns, mid)?;

    let mut quantities = vec![target];
    if quantity > 0.0 {
        quantities.push(quantity);
    }
    let (mut costs, mut limit) = (Vec::new(), 0.0);
    for q in &quantities {
        let (proceeds, price) = liquidation(book, *q, market.taker_fee)?;
        costs.push(q * mid - proceeds);
        limit = price;
    }
    // Fill value marked at the next decision's mid: spread plus the measured post-fill move.
    let markout = |price: f64, model: &Intensity| if policy.markout { interp((price - mid).abs(), &model.markout.delta, &model.markout.value) } else { 0.0 };
    let fee = market.maker_fee;
    let bid_value: Vec<f64> = bid.iter().map(|b| target * (mid - b + markout(*b, &p.intensity.bid)) - fee * target * b).collect();
    let ask_value: Vec<Vec<f64>> = quantities.iter()
        .map(|q| ask.iter().map(|a| q * (a - mid + markout(*a, &p.intensity.ask)) - fee * q * a).collect()).collect();
    let (pick, value) = solve(&Problem {
        bid_value: &bid_value, ask_value: &ask_value, pb: &pb, ob: &ob, pa: &pa, oa: &oa, variance: &variance,
        quantities: &quantities, costs: &costs, gamma: policy.gamma_usdc, mid, funding_rate: p.funding_rate,
        base: now_ns as f64 / 1e9, remaining_steps: (remaining_seconds / STEP as f64).ceil().max(0.0) as usize,
        lock_seconds: policy.lock_seconds as f64,
    });
    let (action, price, quantity) = match (quantity > 0.0, pick) {
        (true, 0) => (Action::Liquidate, Some(limit), quantity),
        (true, 1) => (Action::Wait, None, quantity),
        (true, k) => (Action::Sell, Some(ask[k - 2]), quantity),
        (false, 0) => (Action::Wait, None, target),
        (false, k) => (Action::Buy, Some(bid[k - 1]), target),
    };
    Ok(Decision { action, price, quantity, value, reason: "model".into() })
}

/// Reference policy without a model: quote 5 bp from mid (or the nearest supported
/// distance), liquidate at the holding limit. Prices are not rounded to the tick.
pub fn fixed_quote(p: &Params, book: &Book, quantity: f64, remaining_seconds: f64) -> Result<Decision> {
    let mid = (book.bids.px[0] + book.asks.px[0]) / 2.0;
    let decision = |action, price, quantity| Decision { action, price, quantity, value: 0.0, reason: "fixed".into() };
    if quantity > 0.0 && remaining_seconds <= 0.0 {
        return Ok(decision(Action::Liquidate, Some(liquidation(book, quantity, p.market.taker_fee)?.1), quantity));
    }
    let model = if quantity > 0.0 { &p.intensity.ask } else { &p.intensity.bid };
    let delta = model.min_delta.max(mid * 0.0005);
    Ok(if delta > model.max_delta {
        decision(Action::Wait, None, quantity)
    } else if quantity > 0.0 {
        decision(Action::Sell, Some(mid + delta), quantity)
    } else {
        decision(Action::Buy, Some(mid - delta), p.quantity)
    })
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

    /// Small problems solved by enumerating every plan must agree with the recursion.
    #[test]
    fn recursion_matches_exhaustive_search_on_a_tiny_problem() {
        // Flat, 2 steps, one bid and one ask candidate, no lock inside the horizon, no funding.
        let (pb, ob, pa, oa) = ([0.3], [0.8], [0.4], [0.7]);
        let (bid_value, ask_value, variance, cost, gamma, q) = ([0.05], vec![vec![0.02]], [1e-4, 2e-4], 0.03, 2.0, 1.0);
        let problem = Problem { bid_value: &bid_value, ask_value: &ask_value, pb: &pb, ob: &ob, pa: &pa, oa: &oa, variance: &variance,
                                quantities: &[q], costs: &[cost], gamma, mid: 100.0, funding_rate: 0.0, base: 0.0,
                                remaining_steps: 0, lock_seconds: 15.0 };
        let risk = |i: usize| 0.5 * gamma * q * q * variance[i];
        // By hand, backward. Step 1 (last): held = best of liquidating now, waiting, quoting.
        let held2 = -cost;
        let held1 = (-cost).max(held2 - risk(1)).max(pa[0] * (ask_value[0][0] + 0.0) + (1.0 - pa[0]) * held2 - risk(1) * oa[0]);
        let flat1 = 0f64.max(pb[0] * (bid_value[0] + held2) - risk(1) * (1.0 - ob[0]));
        let quote0 = pb[0] * (bid_value[0] + held1) + (1.0 - pb[0]) * flat1 - risk(0) * (1.0 - ob[0]);
        let (pick, value) = solve(&problem);
        assert!((value - flat1.max(quote0)).abs() < 1e-15, "{value}");
        assert_eq!(pick, usize::from(quote0 > flat1));
    }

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
