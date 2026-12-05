//! Causal log-return variance forecast: one-hour-half-life EWMA of squared 5-s returns
//! (ported from `scripts/volatility.py`).
//!
//! The forecast is flat. A Student-t GARCH(1,1) on these returns fitted persistence ~1e-4
//! (no usable clustering), and the risk term it feeds is small next to fees. Revisit a
//! term-structure model only if gamma * q^2 * variance becomes comparable to fees.
use anyhow::{ensure, Result};
use serde::{Deserialize, Serialize};

pub const SAMPLE_SECONDS: i64 = 5;
/// One hour of 5-s samples: the EWMA half-life and the forecast horizon.
const HOUR_SAMPLES: usize = 720;

#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct Diagnostics {
    pub method: String,
    /// Share of 5-s grid points with an observed mid.
    pub coverage: f64,
    pub returns: usize,
    pub ewma_variance_per_sample: f64,
}

#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct Volatility {
    pub sample_seconds: i64,
    /// Cumulative forecast variance of log returns at 0, 5, 10, ... seconds after `origin`.
    pub cumulative_log_variance: Vec<f64>,
    /// Reporting quantity only.
    pub sigma_daily: f64,
    pub diagnostics: Diagnostics,
    #[serde(with = "crate::time::iso")]
    pub origin: i64,
}

/// `mid` is the 5-s grid ending at `origin_ns`; `NaN` marks a missing sample.
/// Missing samples stay missing: a return never bridges a gap.
pub fn forecast_variance(mid: &[f64], origin_ns: i64) -> Result<Volatility> {
    ensure!(mid.len() >= 500 && mid.last().is_some_and(|m| !m.is_nan()), "Insufficient or stale volatility observations");
    // pandas `ewm(halflife=720, adjust=False, ignore_na=False).mean()`: a missing sample
    // still ages the running mean, and the next observation renormalises the weights.
    let decay = 1.0 - (0.5f64.ln() / HOUR_SAMPLES as f64).exp();
    let alpha = 1.0 / (1.0 + (1.0 / decay - 1.0));
    let (mut mean, mut weight, mut returns) = (f64::NAN, 1.0, 0);
    let log = |m: f64| if m > 0.0 { m.ln() } else { f64::NAN };
    let mut previous = log(mid[0]);
    for &m in &mid[1..] {
        let current = log(m);
        let squared = (current - previous) * (current - previous);
        previous = current;
        if !squared.is_nan() {
            returns += 1;
        }
        if mean.is_nan() {
            mean = squared;
        } else {
            weight *= 1.0 - alpha;
            if !squared.is_nan() {
                if mean != squared {
                    mean = (weight * mean + alpha * squared) / (weight + alpha);
                }
                weight = 1.0;
            }
        }
    }
    ensure!(returns >= 500, "Fewer than 500 observed adjacent returns");
    ensure!(mean.is_finite() && mean >= 0.0, "Invalid EWMA variance");
    let mut cumulative = vec![0.0; HOUR_SAMPLES + 1];
    for i in 1..=HOUR_SAMPLES {
        cumulative[i] = cumulative[i - 1] + mean;
    }
    Ok(Volatility {
        sample_seconds: SAMPLE_SECONDS,
        cumulative_log_variance: cumulative,
        sigma_daily: (mean * 86400.0 / SAMPLE_SECONDS as f64).sqrt(),
        diagnostics: Diagnostics { method: "ewma".into(), returns, ewma_variance_per_sample: mean,
                                   coverage: mid.iter().filter(|m| !m.is_nan()).count() as f64 / mid.len() as f64 },
        origin: origin_ns,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn constant_volatility_is_recovered_and_gaps_never_bridge() {
        // Alternating +/-r log returns: every squared return is r^2, so the EWMA equals r^2.
        let r: f64 = 1e-4;
        let mut mid: Vec<f64> = (0..2000).map(|i| 100.0 * (if i % 2 == 0 { 0.0 } else { r }).exp()).collect();
        let flat = forecast_variance(&mid, 0).unwrap();
        assert!((flat.diagnostics.ewma_variance_per_sample / (r * r) - 1.0).abs() < 1e-9);
        assert_eq!(flat.cumulative_log_variance.len(), 721);
        assert!((flat.cumulative_log_variance[720] / (720.0 * r * r) - 1.0).abs() < 1e-9);
        // A 10 % jump hidden inside a gap must not create a return.
        for m in &mut mid[1000..] {
            *m *= 1.1;
        }
        mid[999] = f64::NAN;
        let gapped = forecast_variance(&mid, 0).unwrap();
        assert_eq!(gapped.diagnostics.returns, flat.diagnostics.returns - 2);
        assert!((gapped.diagnostics.ewma_variance_per_sample / (r * r) - 1.0).abs() < 1e-9);
        // A stale last sample is refused.
        mid[1999] = f64::NAN;
        assert!(forecast_variance(&mid, 0).is_err());
    }
}
