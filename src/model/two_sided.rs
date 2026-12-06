//! The quoting policy: every 15 s the account is flat, long one position or, if it may
//! be, short one. Backward dynamic programming over the planning horizon chooses what to
//! rest in the book: when flat a bid and (with shorts) an ask, chosen together; when
//! holding, one quote against the position, nothing, or closing it at the visible book.
//! (Quoting both sides and holding a short are what the Freqtrade bot could not do.)
//!
//! ```text
//! flat[i]  = flat[i+1] + max over bid b, ask a (either may be absent) of  B(b) + A(a) + p_b p_a C
//!     B(b) = p_b (bid value + long[i+1]  - flat[i+1]) - risk (1 - occ_b) - funding p_b
//!     A(a) = p_a (ask value + short[i+1] - flat[i+1]) - risk (1 - occ_a) + funding p_a
//!     C    = flat[unlock] + flat[i+1] - long[i+1] - short[i+1]    both filled: a round trip inside the step
//! long[i]  = max(-liquidation cost + flat[unlock],  long[i+1] - risk - funding,
//!                max_a  p_a (ask value + flat[unlock]) + (1 - p_a) long[i+1] - risk occ_a - funding (1 - p_a))
//! short[i] = its mirror: cover at the asks, wait, or one bid; a short receives the funding a long pays
//! ```
//!
//! `p`, `occ`, fill value and `risk` are defined in `quote.rs`; `unlock` is the first step
//! after the re-entry lock that follows a round trip; funding is charged at the hour.
//! Fills on the two sides within a step are taken as independent. A flat account with two
//! quotes is charged the sum of the two one-sided risk terms; that ignores that it is flat
//! again once both have filled (second order in the fill probabilities, on the cautious side).
//! Without shorts there is no ask entry and no short state: the flat/long policy of
//! `quote_model.py`, whose arithmetic the flat step then follows term by term (the
//! reference decisions agree to rounding).
use anyhow::{bail, Result};

use super::quote::{arrival, candidates, interp, liquidation, step_variance, target_size, validate_book, Policy};
use crate::calib::intensity::Intensity;
use crate::calib::params::{Params, STEP};
use crate::data::hub::Book;

/// What to rest in the book until the next decision.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Quotes {
    pub bid: Option<f64>,
    pub ask: Option<f64>,
    /// Close the position now, with a marketable limit at this price.
    pub liquidate: Option<f64>,
    /// Size of each quote: one position when flat, the position held otherwise.
    pub quantity: f64,
    /// Expected wealth change of the plan, USDC.
    pub value: f64,
}

/// Cost after the fee, and the limit price, of buying `quantity` from the visible asks.
pub fn cover(book: &Book, quantity: f64, fee: f64) -> Result<(f64, f64)> {
    let (mut remaining, mut gross) = (quantity, 0.0);
    for i in 0..book.asks.n {
        let fill = book.asks.sz[i].min(remaining);
        gross += fill * book.asks.px[i];
        remaining -= fill;
        if remaining < 1e-12 {
            return Ok((gross * (1.0 + fee), book.asks.px[i]));
        }
    }
    bail!("Insufficient visible liquidation depth")
}

/// Cash received (negative: paid) after the fee, and the limit price, of closing
/// `position` (signed) into the visible book.
pub fn close_out(book: &Book, position: f64, fee: f64) -> Result<(f64, f64)> {
    if position > 0.0 {
        liquidation(book, position, fee)
    } else {
        cover(book, -position, fee).map(|(paid, price)| (-paid, price))
    }
}

/// One side's candidates for one quantity: fill probability within a step, expected
/// unfilled share of the step, and the value of a fill.
struct Leg<'a> {
    p: &'a [f64],
    o: &'a [f64],
    value: Vec<f64>,
}

/// A position: long (+1, left through asks) or short (-1, left through bids).
struct Inventory<'a> {
    sign: f64,
    quantity: f64,
    /// Cost of closing it at the visible book now, against mid.
    cost: f64,
    exit: Leg<'a>,
    /// From this step on it can only be liquidated (the holding limit).
    limit: usize,
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum Choice {
    /// Flat: the bid and the ask to rest, by candidate.
    Quote(Option<usize>, Option<usize>),
    Liquidate,
    Wait,
    Exit(usize),
}

struct Problem<'a> {
    /// Entries when flat: a bid and, with shorts, an ask.
    bid: Leg<'a>,
    ask: Option<Leg<'a>>,
    /// A long of one entry size, a short of one entry size if `ask` is set, then the
    /// position actually held if `holding`.
    inventories: Vec<Inventory<'a>>,
    holding: bool,
    variance: &'a [f64],
    quantity: f64,
    gamma: f64,
    mid: f64,
    funding_rate: f64,
    /// Decision time, seconds since the epoch.
    base: f64,
    lock_seconds: f64,
}

/// The largest `b_i.1 + a_j.1 + c b_i.0 a_j.0` over `i` in {none} + `b` and `j` in {none} +
/// `a`. An entry is (fill probability, own gain); "none" is (0, 0).
///
/// For a given `j` the best `i` maximizes gain + t x probability with t = c a_j.0: a
/// vertex of the upper convex hull of the points (probability, gain), found by bisection
/// on the hull's falling slopes. On ties the smaller probability wins, then the first `j`.
/// `rising` lists `b` by rising probability.
fn best_pair(b: &[(f64, f64)], rising: &[usize], a: &[(f64, f64)], c: f64) -> (Option<usize>, Option<usize>, f64) {
    let point = |i: Option<usize>| i.map_or((0.0, 0.0), |i| b[i]);
    let mut hull: Vec<Option<usize>> = vec![None];
    'points: for &i in rising {
        let (x, y) = b[i];
        while let Some(&last) = hull.last() {
            let (x2, y2) = point(last);
            if x2 == x {
                if y2 >= y {
                    continue 'points; // same probability: the larger gain stands, the earlier on a tie
                }
            } else if hull.len() < 2 || { let (x1, y1) = point(hull[hull.len() - 2]); (y2 - y1) * (x - x1) > (y - y1) * (x2 - x1) } {
                break;
            }
            hull.pop(); // on or below the chord to the new point: never the best
        }
        hull.push(Some(i));
    }
    let slopes: Vec<f64> = hull.windows(2).map(|w| (point(w[1]).1 - point(w[0]).1) / (point(w[1]).0 - point(w[0]).0)).collect();
    let (mut best, mut pick, mut at) = (f64::NEG_INFINITY, (None, None), 0);
    for j in std::iter::once(None).chain((0..a.len()).map(Some)) {
        let (pa, gain) = j.map_or((0.0, 0.0), |j| a[j]);
        let t = c * pa;
        // The vertex where the falling slopes pass -t. Neighbouring asks have neighbouring
        // t, so walk there from the last vertex instead of bisecting (half the time of a decision).
        while at < slopes.len() && slopes[at] + t > 0.0 {
            at += 1;
        }
        while at > 0 && slopes[at - 1] + t <= 0.0 {
            at -= 1;
        }
        let i = hull[at];
        let total = gain + point(i).1 + t * point(i).0;
        if total > best {
            (best, pick) = (total, (i, j));
        }
    }
    (pick.0, pick.1, best)
}

/// Backward recursion; returns the choice at step 0 for the position held (or for a flat
/// account) and its value.
fn solve(p: &Problem) -> (Choice, f64) {
    let (n, step) = (p.variance.len(), STEP as f64);
    let mut flat = vec![0.0; n + 1];
    let mut held: Vec<Vec<f64>> = p.inventories.iter().map(|h| { let mut v = vec![0.0; n + 1]; v[n] = -h.cost; v }).collect();
    let mut result = (Choice::Wait, 0.0);
    // Only a two-sided flat account needs the bids in order of probability.
    let mut rising: Vec<usize> = (0..p.ask.as_ref().map_or(0, |_| p.bid.p.len())).collect();
    rising.sort_by(|x, y| p.bid.p[*x].total_cmp(&p.bid.p[*y]));
    for i in (0..n).rev() {
        let (now, next) = (p.base + i as f64 * step, p.base + (i + 1) as f64 * step);
        let unlock = |at: f64| {
            let open = ((at / p.lock_seconds).floor() + 1.0) * p.lock_seconds;
            n.min((i + 1).max(((open - p.base) / step).ceil() as usize))
        };
        let (unlock_now, unlock_fill) = (unlock(now), unlock(next));
        let funding_due = (next / 3600.0).floor() > (now / 3600.0).floor();
        for (j, (h, v)) in p.inventories.iter().zip(&mut held).enumerate() {
            let risk = 0.5 * p.gamma * (h.quantity * h.quantity) * p.variance[i];
            let funding = if funding_due { h.sign * h.quantity * p.mid * p.funding_rate } else { 0.0 };
            let (mut best, mut pick) = (-h.cost + flat[unlock_now], Choice::Liquidate);
            if i < h.limit {
                let wait = v[i + 1] - risk - funding;
                if wait > best {
                    (best, pick) = (wait, Choice::Wait);
                }
                for k in 0..h.exit.p.len() {
                    let score = h.exit.p[k] * (h.exit.value[k] + flat[unlock_fill]) + (1.0 - h.exit.p[k]) * v[i + 1]
                        - risk * h.exit.o[k] - funding * (1.0 - h.exit.p[k]);
                    if score > best {
                        (best, pick) = (score, Choice::Exit(k));
                    }
                }
            }
            v[i] = best;
            if i == 0 && p.holding && j == p.inventories.len() - 1 {
                result = (pick, best);
            }
        }
        let (stay, long) = (flat[i + 1], held[0][i + 1]);
        let risk = 0.5 * p.gamma * (p.quantity * p.quantity) * p.variance[i];
        let funding = if funding_due { p.quantity * p.mid * p.funding_rate } else { 0.0 };
        let (bid, ask, value) = match &p.ask {
            // Flat/long: the best bid against waiting, the first on a tie (as `quote.rs`).
            None => {
                let (b, (mut best, mut pick)) = (&p.bid, (stay, None));
                for k in 0..b.p.len() {
                    let score = b.p[k] * (b.value[k] + long) + (1.0 - b.p[k]) * stay - risk * (1.0 - b.o[k]) - funding * b.p[k];
                    if score > best {
                        (best, pick) = (score, Some(k));
                    }
                }
                (pick, None, best)
            }
            Some(ask) => {
                let short = held[1][i + 1];
                let gains = |leg: &Leg, filled: f64, funding: f64| -> Vec<(f64, f64)> {
                    (0..leg.p.len()).map(|k| (leg.p[k], leg.p[k] * (leg.value[k] + filled - stay) - risk * (1.0 - leg.o[k]) - funding * leg.p[k])).collect()
                };
                let both = flat[unlock_fill] + stay - long - short;
                let (bid, ask, gain) = best_pair(&gains(&p.bid, long, funding), &rising, &gains(ask, short, -funding), both);
                (bid, ask, stay + gain)
            }
        };
        flat[i] = value;
        if i == 0 && !p.holding {
            result = (Choice::Quote(bid, ask), flat[0]);
        }
    }
    result
}

/// The quotes at `now_ns` for an account holding `position` (signed; 0 = flat) with
/// `remaining_seconds` of its holding limit left. `shorts` off gives the flat/long policy.
/// An unusable book or forecast is an error.
pub fn decide(p: &Params, policy: &Policy, book: &Book, now_ns: i64, position: f64, remaining_seconds: f64, shorts: bool) -> Result<Quotes> {
    let mid = validate_book(book, now_ns)?;
    let (decimals, market) = (p.market.sz_decimals, &p.market);
    let Some(target) = target_size(p, policy, book, mid) else { return Ok(Quotes::default()) };
    let bid = candidates(mid, book.bids.px[0], &p.intensity.bid, decimals, true)?;
    let ask = candidates(mid, book.asks.px[0], &p.intensity.ask, decimals, false)?;
    let ((pb, ob), (pa, oa)) = (arrival(&bid, mid, &p.intensity.bid), arrival(&ask, mid, &p.intensity.ask));
    let variance = step_variance(p, policy, now_ns, mid)?;
    // Fill value marked at the next decision's mid: spread plus the measured post-fill move.
    let markout = |price: f64, model: &Intensity| if policy.markout { interp((price - mid).abs(), &model.markout.delta, &model.markout.value) } else { 0.0 };
    let fee = market.maker_fee;
    let buys = |q: f64| Leg { p: &pb, o: &ob, value: bid.iter().map(|b| q * (mid - b + markout(*b, &p.intensity.bid)) - fee * q * b).collect() };
    let sells = |q: f64| Leg { p: &pa, o: &oa, value: ask.iter().map(|a| q * (a - mid + markout(*a, &p.intensity.ask)) - fee * q * a).collect() };
    let long = |q: f64, limit: usize| -> Result<(Inventory, f64)> {
        let (proceeds, price) = liquidation(book, q, market.taker_fee)?;
        Ok((Inventory { sign: 1.0, quantity: q, cost: q * mid - proceeds, exit: sells(q), limit }, price))
    };
    let short = |q: f64, limit: usize| -> Result<(Inventory, f64)> {
        let (paid, price) = cover(book, q, market.taker_fee)?;
        Ok((Inventory { sign: -1.0, quantity: q, cost: paid - q * mid, exit: buys(q), limit }, price))
    };
    let mut inventories = vec![long(target, usize::MAX)?.0];
    if shorts {
        inventories.push(short(target, usize::MAX)?.0);
    }
    let mut marketable = None;
    if position != 0.0 {
        let limit = (remaining_seconds / STEP as f64).ceil().max(0.0) as usize;
        let (inventory, price) = if position > 0.0 { long(position, limit)? } else { short(-position, limit)? };
        inventories.push(inventory);
        marketable = Some(price);
    }
    let (choice, value) = solve(&Problem {
        bid: buys(target), ask: shorts.then(|| sells(target)), inventories, holding: position != 0.0, variance: &variance, quantity: target,
        gamma: policy.gamma_usdc, mid, funding_rate: p.funding_rate, base: now_ns as f64 / 1e9, lock_seconds: policy.lock_seconds as f64,
    });
    let held = Quotes { quantity: position.abs(), value, ..Quotes::default() };
    Ok(match choice {
        Choice::Quote(b, a) => Quotes { bid: b.map(|k| bid[k]), ask: a.map(|k| ask[k]), liquidate: None, quantity: target, value },
        Choice::Liquidate => Quotes { liquidate: marketable, ..held },
        Choice::Wait => held,
        Choice::Exit(k) if position > 0.0 => Quotes { ask: Some(ask[k]), ..held },
        Choice::Exit(k) => Quotes { bid: Some(bid[k]), ..held },
    })
}

/// Reference policy without a model: quotes 5 bp from mid (or the nearest supported
/// distance) on the sides the position allows, liquidation at the holding limit. Prices
/// are not rounded to the tick.
pub fn fixed_quote(p: &Params, book: &Book, position: f64, remaining_seconds: f64, shorts: bool) -> Result<Quotes> {
    let mid = (book.bids.px[0] + book.asks.px[0]) / 2.0;
    if position != 0.0 && remaining_seconds <= 0.0 {
        return Ok(Quotes { liquidate: Some(close_out(book, position, p.market.taker_fee)?.1), quantity: position.abs(), ..Quotes::default() });
    }
    let quote = |model: &Intensity, side: f64| {
        let delta = model.min_delta.max(mid * 0.0005);
        (delta <= model.max_delta).then(|| mid + side * delta)
    };
    Ok(Quotes { bid: if position <= 0.0 { quote(&p.intensity.bid, -1.0) } else { None },
                ask: if position > 0.0 || (shorts && position == 0.0) { quote(&p.intensity.ask, 1.0) } else { None },
                liquidate: None, quantity: if position == 0.0 { p.quantity } else { position.abs() }, value: 0.0 })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Uniform numbers in [0, 1) from a fixed seed.
    struct Draw(u64);
    impl Draw {
        fn next(&mut self) -> f64 {
            self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (self.0 >> 11) as f64 / (1u64 << 53) as f64
        }
        fn list(&mut self, n: usize, low: f64, high: f64) -> Vec<f64> {
            (0..n).map(|_| low + (high - low) * self.next()).collect()
        }
    }

    /// The hull search finds what trying every pair finds, for either sign of the coupling.
    #[test]
    fn best_pair_equals_trying_every_pair() {
        let mut draw = Draw(7);
        for case in 0..2000 {
            let (nb, na) = ((draw.next() * 7.0) as usize, (draw.next() * 7.0) as usize);
            let entries = |draw: &mut Draw, n: usize| -> Vec<(f64, f64)> { (0..n).map(|_| (draw.next(), draw.next() * 2.0 - 1.2)).collect() };
            let (b, a, c) = (entries(&mut draw, nb), entries(&mut draw, na), draw.next() * 6.0 - 3.0);
            let mut best = f64::NEG_INFINITY;
            for i in std::iter::once((0.0, 0.0)).chain(b.iter().copied()) {
                for j in std::iter::once((0.0, 0.0)).chain(a.iter().copied()) {
                    best = best.max(i.1 + j.1 + c * i.0 * j.0);
                }
            }
            let mut rising: Vec<usize> = (0..b.len()).collect();
            rising.sort_by(|x, y| b[*x].0.total_cmp(&b[*y].0));
            let (i, j, value) = best_pair(&b, &rising, &a, c);
            let (pi, pj) = (i.map_or((0.0, 0.0), |i| b[i]), j.map_or((0.0, 0.0), |j| a[j]));
            assert!((value - best).abs() < 1e-12, "case {case}: {value} vs {best}");
            assert!((pi.1 + pj.1 + c * pi.0 * pj.0 - value).abs() < 1e-12, "case {case}: the pair returned does not give the value");
        }
    }

    struct Setup {
        pb: Vec<f64>, ob: Vec<f64>, bid_value: Vec<f64>,
        pa: Vec<f64>, oa: Vec<f64>, ask_value: Vec<f64>,
        variance: Vec<f64>, long_cost: f64, short_cost: f64, funding_rate: f64, base: f64,
    }

    impl Setup {
        fn random(draw: &mut Draw, steps: usize) -> Self {
            let (nb, na) = (1 + (draw.next() * 3.0) as usize, 1 + (draw.next() * 3.0) as usize);
            Setup { pb: draw.list(nb, 0.05, 0.9), ob: draw.list(nb, 0.5, 1.0), bid_value: draw.list(nb, -0.02, 0.05),
                    pa: draw.list(na, 0.05, 0.9), oa: draw.list(na, 0.5, 1.0), ask_value: draw.list(na, -0.02, 0.05),
                    variance: draw.list(steps, 1e-5, 4e-4), long_cost: 0.01 + 0.03 * draw.next(), short_cost: 0.01 + 0.03 * draw.next(),
                    funding_rate: 2e-4 * (draw.next() - 0.5), base: 3600.0 * 500.0 - 20.0 }
        }

        /// The same market seen from the other side: bids and asks, long and short, and the sign of funding swapped.
        fn mirrored(&self) -> Self {
            Setup { pb: self.pa.clone(), ob: self.oa.clone(), bid_value: self.ask_value.clone(), pa: self.pb.clone(), oa: self.ob.clone(),
                    ask_value: self.bid_value.clone(), variance: self.variance.clone(), long_cost: self.short_cost, short_cost: self.long_cost,
                    funding_rate: -self.funding_rate, base: self.base }
        }

        fn problem(&self, shorts: bool, held: Option<(f64, usize)>) -> Problem<'_> {
            let buys = || Leg { p: &self.pb, o: &self.ob, value: self.bid_value.clone() };
            let sells = || Leg { p: &self.pa, o: &self.oa, value: self.ask_value.clone() };
            let long = |limit| Inventory { sign: 1.0, quantity: 1.0, cost: self.long_cost, exit: sells(), limit };
            let short = |limit| Inventory { sign: -1.0, quantity: 1.0, cost: self.short_cost, exit: buys(), limit };
            let mut inventories = vec![long(usize::MAX)];
            if shorts {
                inventories.push(short(usize::MAX));
            }
            if let Some((sign, limit)) = held {
                inventories.push(if sign > 0.0 { long(limit) } else { short(limit) });
            }
            Problem { bid: buys(), ask: shorts.then(sells), inventories, holding: held.is_some(), variance: &self.variance, quantity: 1.0,
                      gamma: 2.0, mid: 100.0, funding_rate: self.funding_rate, base: self.base, lock_seconds: 45.0 }
        }

        /// The model's value by its definition: every action, and for a flat account the
        /// four outcomes of a step (neither fills, one, the other, both). Without `shorts`
        /// a flat account has no ask.
        fn brute(&self, i: usize, state: i32, shorts: bool) -> f64 {
            let (n, step) = (self.variance.len(), STEP as f64);
            if i == n {
                return match state { 0 => 0.0, 1 => -self.long_cost, _ => -self.short_cost };
            }
            let (now, next) = (self.base + i as f64 * step, self.base + (i + 1) as f64 * step);
            let unlock = |at: f64| n.min((i + 1).max(((((at / 45.0).floor() + 1.0) * 45.0 - self.base) / step).ceil() as usize));
            let risk = 0.5 * 2.0 * self.variance[i];
            let funding = if (next / 3600.0).floor() > (now / 3600.0).floor() { 100.0 * self.funding_rate } else { 0.0 };
            let none = (0.0, 1.0, 0.0);
            let bids = || std::iter::once(none).chain((0..self.pb.len()).map(|k| (self.pb[k], self.ob[k], self.bid_value[k])));
            let asks = || std::iter::once(none).chain((0..self.pa.len()).map(|k| (self.pa[k], self.oa[k], self.ask_value[k])));
            if state == 0 {
                let (stay, long, round_trip) = (self.brute(i + 1, 0, shorts), self.brute(i + 1, 1, shorts), self.brute(unlock(next), 0, shorts));
                let short = if shorts { self.brute(i + 1, -1, shorts) } else { 0.0 };
                let mut best = f64::NEG_INFINITY;
                for (pb, ob, bv) in bids() {
                    for (pa, oa, av) in asks().take(if shorts { usize::MAX } else { 1 }) {
                        best = best.max((1.0 - pb) * (1.0 - pa) * stay + pb * (1.0 - pa) * (bv + long) + pa * (1.0 - pb) * (av + short)
                                        + pb * pa * (bv + av + round_trip) - risk * ((1.0 - ob) + (1.0 - oa)) - funding * (pb - pa));
                    }
                }
                return best;
            }
            let (sign, cost) = if state > 0 { (1.0, self.long_cost) } else { (-1.0, self.short_cost) };
            let (keep, closed) = (self.brute(i + 1, state, shorts), self.brute(unlock(next), 0, shorts));
            let mut best = -cost + self.brute(unlock(now), 0, shorts);
            for (p, o, value) in if state > 0 { asks().collect::<Vec<_>>() } else { bids().collect::<Vec<_>>() } {
                best = best.max(p * (value + closed) + (1.0 - p) * keep - risk * o - sign * funding * (1.0 - p));
            }
            best
        }
    }

    /// The recursion gives the value the model's definition gives, flat, long and short,
    /// across an hour boundary (funding) and the re-entry lock.
    #[test]
    fn recursion_equals_the_definition() {
        let mut draw = Draw(11);
        for case in 0..60 {
            let setup = Setup::random(&mut draw, 5);
            for (held, state, shorts) in [(None, 0, true), (Some((1.0, usize::MAX)), 1, true), (Some((-1.0, usize::MAX)), -1, true),
                                          (None, 0, false), (Some((1.0, usize::MAX)), 1, false)] {
                let (_, value) = solve(&setup.problem(shorts, held));
                let want = setup.brute(0, state, shorts);
                assert!((value - want).abs() < 1e-12, "case {case}, state {state}, shorts {shorts}: {value} vs {want}");
            }
        }
    }

    /// Bids and asks, long and short swapped (and the funding sign): same values, quotes swapped.
    #[test]
    fn the_mirrored_market_gives_the_mirrored_plan() {
        let mut draw = Draw(3);
        for case in 0..200 {
            let setup = Setup::random(&mut draw, 8);
            let mirror = setup.mirrored();
            let (flat, value) = solve(&setup.problem(true, None));
            let (mirrored, mirrored_value) = solve(&mirror.problem(true, None));
            assert!((value - mirrored_value).abs() < 1e-12, "case {case}");
            let (Choice::Quote(b, a), Choice::Quote(mb, ma)) = (flat, mirrored) else { panic!("flat accounts quote") };
            assert_eq!((b, a), (ma, mb), "case {case}");
            let (long, long_value) = solve(&setup.problem(true, Some((1.0, 3))));
            let (short, short_value) = solve(&mirror.problem(true, Some((-1.0, 3))));
            assert!((long_value - short_value).abs() < 1e-12 && long == short, "case {case}: {long:?} {short:?}");
        }
    }

    /// A short receives what a long pays: with a positive rate and an hour boundary one
    /// step away, waiting is worth more to the short by twice the payment.
    #[test]
    fn a_short_receives_funding() {
        let setup = Setup { pb: vec![], ob: vec![], bid_value: vec![], pa: vec![], oa: vec![], ask_value: vec![], variance: vec![0.0],
                            long_cost: 0.0, short_cost: 0.0, funding_rate: 1e-4, base: 3600.0 * 500.0 - 10.0 };
        let (long, short) = (solve(&setup.problem(true, Some((1.0, usize::MAX)))), solve(&setup.problem(true, Some((-1.0, usize::MAX)))));
        // The long liquidates at no cost rather than pay 0.01; the short waits and earns it.
        assert_eq!((long.0, short.0), (Choice::Liquidate, Choice::Wait));
        assert!(long.1.abs() < 1e-15 && (short.1 - 0.01).abs() < 1e-15, "{} {}", long.1, short.1);
    }

    /// Past the holding limit a position can only be liquidated, and its size is never exceeded:
    /// a holder is offered an exit, not an entry.
    #[test]
    fn the_holding_limit_forces_liquidation() {
        let mut draw = Draw(5);
        let setup = Setup::random(&mut draw, 6);
        for sign in [1.0, -1.0] {
            assert_eq!(solve(&setup.problem(true, Some((sign, 0)))).0, Choice::Liquidate);
            assert!(!matches!(solve(&setup.problem(true, Some((sign, 6)))).0, Choice::Quote(..)));
        }
    }
}
