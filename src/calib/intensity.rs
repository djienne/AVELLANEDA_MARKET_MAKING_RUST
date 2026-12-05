//! Size-aware crossing intensity and post-fill markout (ported from `scripts/intensity.py`).
//!
//! Model: the deepest full-quantity crossing D of a window of `seconds` has
//! `P(D < d) = exp(-A * seconds * exp(-k d))`, with A in 1/s and k in 1/price.
//! Depths are known to the tick, so the likelihood is interval-censored and depends on
//! the data only through the count per tick bin: a fit costs O(bins), not O(windows).
use std::collections::BTreeMap;

use anyhow::{bail, ensure, Result};
use serde::{Deserialize, Serialize};

const UNIDENTIFIABLE: &str = "Intensity fit failed or is unidentifiable";
/// Python's L-BFGS-B box on (ln A, ln k_tick); a solution within 1e-4 of it is rejected.
const LN_A: (f64, f64) = (-20.0, 8.0);
const LN_K: (f64, f64) = (-12.0, 8.0);

#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct Calibration {
    pub delta: Vec<f64>,
    /// Share of windows whose crossing went deeper than each distance.
    pub observed: Vec<f64>,
    pub predicted: Vec<f64>,
}

/// m(d) = sign * E[mid(t + window) - mid(t) | full-quantity crossing deeper than d].
#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct Markout {
    pub delta: Vec<f64>,
    pub value: Vec<f64>,
    pub horizon_seconds: i64,
}

#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct Intensity {
    #[serde(rename = "A")]
    pub a: f64,
    pub k: f64,
    pub min_delta: f64,
    pub max_delta: f64,
    pub quantity: f64,
    pub windows: usize,
    pub crossings: usize,
    pub calibration: Calibration,
    pub probability_rmse: f64,
    pub markout: Markout,
}

/// Windows per tick bin, `floor(depth / tick)`, in bin order. Bin 0 is left-censored.
fn histogram(depths: &[f64], tick: f64) -> Vec<(f64, f64)> {
    let mut counts = BTreeMap::new();
    for depth in depths {
        *counts.entry((depth.max(0.0) / tick).floor() as i64).or_insert(0.0) += 1.0;
    }
    counts.into_iter().map(|(bin, count)| (bin as f64, count)).collect()
}

/// Mean negative log-likelihood with gradient and Hessian `[uu, uk, kk]` in
/// `u = ln(A * seconds)` and `kappa = k * tick`.
///
/// With `G(b) = exp(u - kappa b)`: bin 0 has log-probability `-G(1)`; bin b > 0 has
/// `-G(b+1) + ln(1 - exp(-(G(b) - G(b+1))))`.
fn objective(bins: &[(f64, f64)], windows: f64, u: f64, kappa: f64) -> (f64, [f64; 2], [f64; 3]) {
    let (mut value, mut grad, mut hess) = (0.0, [0.0; 2], [0.0; 3]);
    for &(b, count) in bins {
        let upper = (u - kappa * (b + 1.0)).exp();
        let mut term = (-upper, [-upper, (b + 1.0) * upper], [-upper, (b + 1.0) * upper, -(b + 1.0) * (b + 1.0) * upper]);
        if b > 0.0 {
            let lower = (u - kappa * b).exp();
            let d = lower - upper;
            let (d_k, d_kk) = (-b * lower + (b + 1.0) * upper, b * b * lower - (b + 1.0) * (b + 1.0) * upper);
            // h(d) = ln(1 - exp(-d)); h' = 1 / expm1(d); h'' = -(h' + h'^2).
            let h1 = 1.0 / d.exp_m1();
            let h2 = -(h1 + h1 * h1);
            term.0 += (-(-d).exp_m1()).ln();
            term.1[0] += h1 * d;
            term.1[1] += h1 * d_k;
            term.2[0] += h2 * d * d + h1 * d;
            term.2[1] += h2 * d * d_k + h1 * d_k;
            term.2[2] += h2 * d_k * d_k + h1 * d_kk;
        }
        value -= count * term.0;
        for i in 0..2 {
            grad[i] -= count * term.1[i];
        }
        for i in 0..3 {
            hess[i] -= count * term.2[i];
        }
    }
    (value / windows, grad.map(|g| g / windows), hess.map(|h| h / windows))
}

/// Mean negative log-likelihood at given `A` (1/s) and `k` (1/price); infinite if undefined.
pub fn mean_nll(depths: &[f64], tick: f64, seconds: f64, a: f64, k: f64) -> f64 {
    let value = objective(&histogram(depths, tick), depths.len() as f64, (a * seconds).ln(), k * tick).0;
    if value.is_finite() { value } else { f64::INFINITY }
}

/// Maximum-likelihood `(A, k)`: Levenberg-damped Newton on the two parameters.
pub fn fit_maxima(depths: &[f64], tick: f64, seconds: f64) -> Result<(f64, f64)> {
    let bins = histogram(depths, tick);
    let windows = depths.len() as f64;
    let quiet = bins.first().filter(|bin| bin.0 == 0.0).map_or(0.0, |bin| bin.1);
    ensure!(windows > quiet, "No identifiable crossing tail");
    // Same starting point as the Python fit.
    let mean_bin = bins.iter().map(|(bin, count)| bin * count).sum::<f64>() / (windows - quiet);
    let k0 = 1.0 / mean_bin.max(1.0);
    let a0 = (-(quiet / windows).max(0.01).ln() / seconds * k0.exp()).max(1e-5);
    let (mut u, mut kappa) = ((a0 * seconds).ln(), k0);
    let (mut value, mut grad, mut hess) = objective(&bins, windows, u, kappa);
    ensure!(value.is_finite(), UNIDENTIFIABLE);
    let mut damping = 0.0;
    for _ in 0..500 {
        if grad[0].abs().max(grad[1].abs()) < 1e-12 || damping > 1e12 {
            break;
        }
        let (h_uu, h_uk, h_kk) = (hess[0] + damping, hess[1], hess[2] + damping);
        let det = h_uu * h_kk - h_uk * h_uk;
        let trial = (h_uu > 0.0 && det > 0.0).then(|| {
            (u + (-grad[0] * h_kk + grad[1] * h_uk) / det, kappa + (grad[0] * h_uk - grad[1] * h_uu) / det)
        }).filter(|trial| trial.1 > 0.0).map(|trial| (trial, objective(&bins, windows, trial.0, trial.1)));
        match trial {
            Some(((next_u, next_kappa), next)) if next.0.is_finite() && next.0 <= value => {
                let moved = (next_u - u).abs() + (next_kappa - kappa).abs();
                (u, kappa, value, grad, hess) = (next_u, next_kappa, next.0, next.1, next.2);
                damping /= 10.0;
                if moved < 1e-15 * (1.0 + u.abs() + kappa) {
                    break;
                }
            }
            _ => damping = if damping == 0.0 { 1e-6 * (hess[0].abs() + hess[2].abs()).max(1e-12) } else { damping * 10.0 },
        }
    }
    let (ln_a, ln_k) = (u - seconds.ln(), kappa.ln());
    let inside = |x: f64, (low, high): (f64, f64)| x > low + 1e-4 && x < high - 1e-4;
    if grad[0].abs().max(grad[1].abs()) > 1e-7 || !inside(ln_a, LN_A) || !inside(ln_k, LN_K) {
        bail!(UNIDENTIFIABLE);
    }
    Ok((ln_a.exp(), kappa / tick))
}

/// numpy `linspace(start, stop, points)`.
pub fn linspace(start: f64, stop: f64, points: usize) -> Vec<f64> {
    let step = (stop - start) / (points - 1) as f64;
    let mut out: Vec<f64> = (0..points).map(|i| i as f64 * step + start).collect();
    out[points - 1] = stop;
    out
}

/// Markout by distance; the grid stops at the first distance with fewer than `min_fills`
/// observed moves. Plain conditional means, no smoothing.
/// Ceiling: O(distances * windows), a few 1e5 operations per fit.
pub fn fill_markout(depths: &[f64], moves: &[f64], delta: &[f64], sign: f64, min_fills: usize) -> Result<Markout> {
    let mut distances = delta.to_vec();
    distances.sort_by(f64::total_cmp);
    distances.dedup();
    let mut out = Markout { delta: Vec::new(), value: Vec::new(), horizon_seconds: 15 };
    for d in distances {
        let hits: Vec<f64> = depths.iter().zip(moves).filter(|(depth, mv)| mv.is_finite() && **depth > d).map(|(_, mv)| *mv).collect();
        if hits.len() < min_fills {
            break;
        }
        out.delta.push(d);
        out.value.push(sign * hits.iter().sum::<f64>() / hits.len() as f64);
    }
    ensure!(!out.delta.is_empty(), "No supported markout distance");
    Ok(out)
}

/// Fit one side. `depths` and `moves` are per accepted window; `sign` is +1 for bids
/// (long after the fill) and -1 for asks. Quotes are confined to distances with at least
/// 20 supporting crossings and 20 observed post-fill moves.
pub fn estimate_intensity(depths: &[f64], moves: &[f64], tick: f64, seconds: f64, quantity: f64, sign: f64) -> Result<Intensity> {
    ensure!(depths.iter().all(|d| d.is_finite()) && tick > 0.0, "Invalid crossing observations");
    let crossings = depths.iter().filter(|d| **d >= tick).count();
    ensure!(depths.len() >= 1000 && crossings >= 30,
            "Insufficient intensity observations: {} windows, {crossings} crossings", depths.len());
    let (a, k) = fit_maxima(depths, tick, seconds)?;
    // Quotes beyond the 20th deepest crossing would be unsupported extrapolation.
    let mut ordered = depths.to_vec();
    ordered.sort_by(|x, y| y.total_cmp(x));
    let twentieth = if ordered[19] > 0.0 { ordered[19].next_down() } else { ordered[19] };
    let max_delta = (twentieth / tick).floor() * tick;
    ensure!(max_delta >= tick, "Fewer than 20 supporting crossings beyond one tick");
    let delta = linspace(tick, max_delta, ((max_delta / tick) as usize).clamp(2, 20));
    let observed: Vec<f64> = delta.iter().map(|d| depths.iter().filter(|x| *x > d).count() as f64 / depths.len() as f64).collect();
    let predicted: Vec<f64> = delta.iter().map(|d| -(-a * seconds * (-k * d).exp()).exp_m1()).collect();
    let rmse = (predicted.iter().zip(&observed).map(|(p, o)| (p - o) * (p - o)).sum::<f64>() / delta.len() as f64).sqrt();
    let markout = fill_markout(depths, moves, &delta, sign, 20)?;
    // Quote only where both the fill probability and the post-fill move are supported.
    let max_delta = max_delta.min(*markout.delta.last().expect("non-empty markout"));
    Ok(Intensity { a, k, min_delta: tick, max_delta, quantity, windows: depths.len(), crossings,
                   calibration: Calibration { delta, observed, predicted }, probability_rmse: rmse, markout })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Deterministic uniform(0, 1) stream (SplitMix64).
    fn uniform(state: &mut u64) -> f64 {
        *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = *state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        ((z ^ (z >> 31)) >> 11) as f64 / (1u64 << 53) as f64
    }

    /// Inverse-CDF draws of D from the model, rounded down to the tick as real depths are.
    fn synthetic(a: f64, k: f64, tick: f64, seconds: f64, n: usize) -> Vec<f64> {
        let mut state = 7;
        (0..n).map(|_| {
            let depth = -(-uniform(&mut state).ln() / (a * seconds)).ln() / k;
            (depth.max(0.0) / tick).floor() * tick
        }).collect()
    }

    #[test]
    fn recovers_known_parameters() {
        let (a, k, tick) = (0.01, 4000.0, 1e-5);
        let depths = synthetic(a, k, tick, 15.0, 400_000);
        let (fit_a, fit_k) = fit_maxima(&depths, tick, 15.0).unwrap();
        assert!((fit_a / a - 1.0).abs() < 0.03 && (fit_k / k - 1.0).abs() < 0.03, "A={fit_a} k={fit_k}");
    }

    #[test]
    fn gradient_and_hessian_match_finite_differences() {
        let depths = synthetic(0.02, 3000.0, 1e-5, 15.0, 5_000);
        let bins = histogram(&depths, 1e-5);
        let (n, u, kappa, e) = (depths.len() as f64, -1.3, 0.04, 1e-5);
        let (_, grad, hess) = objective(&bins, n, u, kappa);
        let f = |du: f64, dk: f64| objective(&bins, n, u + du, kappa + dk);
        let numeric = [(f(e, 0.0).0 - f(-e, 0.0).0) / (2.0 * e), (f(0.0, e).0 - f(0.0, -e).0) / (2.0 * e)];
        let numeric_h = [(f(e, 0.0).1[0] - f(-e, 0.0).1[0]) / (2.0 * e), (f(0.0, e).1[0] - f(0.0, -e).1[0]) / (2.0 * e),
                         (f(0.0, e).1[1] - f(0.0, -e).1[1]) / (2.0 * e)];
        for (got, want) in grad.iter().zip(numeric).chain(hess.iter().zip(numeric_h)) {
            assert!((got - want).abs() < 1e-6 * want.abs().max(1.0), "{got} vs {want}");
        }
        // Near the optimum the objective is convex: positive-definite Hessian.
        assert!(hess[0] > 0.0 && hess[0] * hess[2] - hess[1] * hess[1] > 0.0);
    }

    #[test]
    fn unidentifiable_data_fail_closed() {
        assert!(fit_maxima(&[0.0; 2000], 1e-5, 15.0).is_err()); // no crossing tail
        assert!(estimate_intensity(&[0.0; 500], &[0.0; 500], 1e-5, 15.0, 1.0, 1.0).is_err()); // too few windows
    }

    #[test]
    fn linspace_matches_numpy_endpoints() {
        assert_eq!(linspace(1.0, 1.0, 2), [1.0, 1.0]);
        assert_eq!(linspace(0.0, 1.0, 5), [0.0, 0.25, 0.5, 0.75, 1.0]);
    }
}
