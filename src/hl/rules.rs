//! Hyperliquid perp price/size rules, ported from the Python reference (`scripts/utils.py`).
//!
//! Prices: at most 5 significant figures and at most `6 - szDecimals` decimals (perps);
//! the tick is capped at 1.0, so integer prices are always valid. Sizes: `szDecimals`.
//! Powers of ten use `powf` (libm `pow`), not `powi`, to match CPython bit for bit.

/// Tick size for a perp price: `max(10^-(6-szd), min(1, 10^(floor(log10 p) - 4)))`.
pub fn tick_size(price: f64, sz_decimals: u32) -> anyhow::Result<f64> {
    anyhow::ensure!(
        price.is_finite() && price > 0.0 && sz_decimals <= 6,
        "invalid price or size precision"
    );
    let floor = 10f64.powf(-(6.0 - f64::from(sz_decimals)));
    let sig = 10f64.powf(price.log10().floor() - 4.0);
    Ok(floor.max(sig.min(1.0)))
}

/// Round a price onto the tick grid: down for bids, up for asks (1e-9 tick tolerance).
pub fn round_price(price: f64, sz_decimals: u32, buy: bool) -> anyhow::Result<f64> {
    let tick = tick_size(price, sz_decimals)?;
    let steps = if buy { (price / tick + 1e-9).floor() } else { (price / tick - 1e-9).ceil() };
    Ok(round_decimals(steps * tick, 6 - sz_decimals))
}

/// Python's `round(x, n)` for floats: the correctly rounded decimal of the exact binary
/// value. Rust's `{:.n}` formatting is also exact, so a format/parse round trip matches.
pub fn round_decimals(x: f64, decimals: u32) -> f64 {
    format!("{:.*}", decimals as usize, x).parse().unwrap_or(x)
}

/// Largest whole number of size units not above `value`: `floor(value / unit + 1e-9) * unit`.
pub fn floor_size(value: f64, sz_decimals: u32) -> f64 {
    let unit = 10f64.powf(-f64::from(sz_decimals));
    round_decimals((value / unit + 1e-9).floor() * unit, sz_decimals)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn five_significant_figures_and_decimal_cap() {
        assert_eq!(tick_size(0.254_095, 1).unwrap(), 1e-5); // MNT: 5 sig figs
        assert_eq!(tick_size(3_412.5, 4).unwrap(), 0.1); // 5 sig figs
        assert_eq!(tick_size(0.000_012_34, 0).unwrap(), 1e-6); // capped by 6 - szDecimals
        assert_eq!(tick_size(250_000.0, 5).unwrap(), 1.0); // integer prices always valid
        assert!(tick_size(0.0, 1).is_err());
    }

    #[test]
    fn rounding_direction() {
        assert_eq!(round_price(0.254_096_7, 1, true).unwrap(), 0.25409);
        assert_eq!(round_price(0.254_096_7, 1, false).unwrap(), 0.2541);
        assert_eq!(round_price(0.25409, 1, true).unwrap(), 0.25409); // on-grid stays put
    }
}
