//! One calibration result and its validity gates (ported from
//! `calculate_avellaneda_parameters.estimate` and `quote_model.validate_params`).
//!
//! The JSON form is the Python parameter file, so either implementation can read the other's.
use anyhow::{bail, ensure, Context, Result};
use serde::{Deserialize, Serialize};

use super::grid::{mid_grid, quotes, trade_obs, Top};
use super::intensity::{estimate_intensity, Intensity};
use super::volatility::{forecast_variance, Volatility, SAMPLE_SECONDS};
use super::windows::window_depths;
use crate::data::hub::{Ctx, Hub, Market, Trade};
use crate::hl::rules::{round_decimals, tick_size};
use crate::time::{ceil_to, floor_to, iso, DAY, HOUR, MINUTE, SECOND};

/// Decision interval and the window of one quote exposure, seconds.
pub const STEP: i64 = 15;
/// Planning horizon and maximum holding time, seconds.
pub const HORIZON: i64 = 1800;
/// Declared research risk preference, 1/USDC. Not a fitted market property.
pub const GAMMA_USDC: f64 = 2.0;
/// Minimum share of observed 5-s prices and of complete quote-exposure windows.
pub const MIN_COVERAGE: f64 = 0.90;

#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct RejectedClocks {
    pub orderbooks: usize,
    pub trades: usize,
}

#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct Sides {
    pub bid: Intensity,
    pub ask: Intensity,
}

#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct Params {
    pub pair: String,
    /// When the estimate became usable.
    #[serde(with = "iso")]
    pub timestamp: i64,
    pub data_valid: bool,
    #[serde(default)]
    pub reasons: Vec<String>,
    /// Research mode: fitted on the observed windows of a day with capture gaps. The 90 %
    /// coverage gates are replaced by six observed hours, and a replay must opt in.
    #[serde(default)]
    pub research_observed_windows: bool,
    pub gamma_usdc: f64,
    #[serde(with = "iso")]
    pub data_start: i64,
    #[serde(with = "iso")]
    pub data_end: i64,
    #[serde(with = "iso")]
    pub trade_data_end: i64,
    #[serde(with = "iso")]
    pub expires_at: i64,
    pub rejected_clocks: RejectedClocks,
    pub coverage: f64,
    pub observed_price_seconds: i64,
    pub intensity_coverage: f64,
    pub observed_exposure_seconds: i64,
    pub market: Market,
    /// Last observed mid, USDC per base unit.
    pub reference_mid: f64,
    /// Order size the intensity was calibrated for, base units.
    pub quantity: f64,
    pub volatility: Volatility,
    pub intensity: Sides,
    /// Current hourly funding rate from the asset context.
    pub funding_rate: f64,
}

/// Observations available to one estimate. Slices may extend beyond the 24-h window.
pub struct Inputs<'a> {
    pub tops: &'a [Top],
    pub trades: &'a [Trade],
    pub contexts: &'a [Ctx],
    pub market: &'a Market,
}

/// Estimate from a trailing 24-h window ending at `asof_ns`, using only observations
/// available by then. Soft failures are listed in `reasons` (`data_valid` false);
/// an unusable input is an error. Either way no entry may use the result.
/// `gap_aware` is the research mode described on `Params::research_observed_windows`.
pub fn estimate(pair: &str, inputs: &Inputs, asof_ns: i64, stake: f64, gap_aware: bool) -> Result<Params> {
    estimate_variants(pair, inputs, asof_ns, stake, gap_aware, &[STEP])?.remove(0)
}

/// `estimate` once per markout horizon: the seconds after a fill at which its value is
/// marked (15 = the next decision, the reference). Everything else is shared. The outer
/// error is a failure common to all; a horizon can also fail alone.
pub fn estimate_variants(pair: &str, inputs: &Inputs, asof_ns: i64, stake: f64, gap_aware: bool, horizons: &[i64]) -> Result<Vec<Result<Params>>> {
    let start = asof_ns - DAY;
    let quotes = quotes(inputs.tops, start, asof_ns);
    let (first, last) = (quotes.first().context("No current book observations")?, quotes[quotes.len() - 1]);
    let (data_start, data_end) = (start.max(first.event_ns), last.event_ns);
    let mut reasons = Vec::new();
    if asof_ns - data_end > 10 * MINUTE {
        reasons.push("Book capture is more than ten minutes old".to_string());
    }
    if data_end - data_start < 6 * HOUR {
        reasons.push("Need six hours of observations".to_string());
    }
    if !last.clock_valid {
        reasons.push("Latest book clock invalid".to_string());
    }
    let sample = SAMPLE_SECONDS * SECOND;
    let grid_end = floor_to(data_end, sample);
    let mid5 = mid_grid(&quotes, ceil_to(data_start, sample), grid_end, sample).mid;
    let observed = mid5.iter().filter(|m| !m.is_nan()).count();
    let coverage = if mid5.is_empty() { 0.0 } else { observed as f64 / mid5.len() as f64 };
    if !gap_aware && coverage < MIN_COVERAGE {
        reasons.push("Book coverage below 90%".to_string());
    }
    if gap_aware && (observed as i64 * SAMPLE_SECONDS) < 6 * 3600 {
        reasons.push("Need six hours of observed prices".to_string());
    }

    let market = inputs.market;
    let unit = 10f64.powf(-f64::from(market.sz_decimals));
    let quantity = round_decimals((stake / last.mid / unit).floor() * unit, market.sz_decimals);
    ensure!(quantity > 0.0, "Stake is below one quantity increment");
    let volatility = forecast_variance(&mid5, grid_end)?;

    let trades = trade_obs(inputs.trades, data_start, asof_ns);
    let trade_data_end = trades.iter().filter(|t| t.clock_valid).map(|t| t.event_ns).max()
        .context("No captured trades with valid clocks")?;
    if asof_ns - trade_data_end > 10 * MINUTE {
        reasons.push("Trade capture is more than ten minutes old".to_string());
    }
    let width = STEP * SECOND;
    let seconds = mid_grid(&quotes, ceil_to(data_start, width), floor_to(data_end, width), SECOND);
    let windows = window_depths(&seconds, &trades, data_start, data_end, quantity, STEP)?;
    if !gap_aware && windows.coverage < MIN_COVERAGE {
        reasons.push("Quote exposure coverage below 90%".to_string());
    }
    if gap_aware && (windows.start_ns.len() as i64 * STEP) < 6 * 3600 {
        reasons.push("Need six hours of complete observed quote windows".to_string());
    }
    let tick = tick_size(last.mid, market.sz_decimals)?;
    let context = inputs.contexts.iter().filter(|c| (asof_ns - 10 * MINUTE..=asof_ns).contains(&c.received_ns))
        .max_by_key(|c| c.received_ns).context("No recent funding context")?;
    let funding_rate = context.funding.filter(|f| f.is_finite()).context("Invalid funding rate")?;
    let rejected_clocks = RejectedClocks { orderbooks: quotes.iter().filter(|q| !q.clock_valid).count(),
                                           trades: trades.iter().filter(|t| !t.clock_valid).count() };

    Ok(horizons.iter().map(|&horizon| {
        // Mid change from the window start to `horizon` seconds later; unobserved = NaN.
        let moves: Vec<f64> = if horizon == STEP { windows.mid_move.clone() } else {
            windows.start_ns.iter().zip(&windows.mid).map(|(t, mid)| seconds.at(t + horizon * SECOND) - mid).collect()
        };
        let side = |depths: &[f64], sign| {
            let mut model = estimate_intensity(depths, &moves, tick, STEP as f64, quantity, sign)?;
            model.markout.horizon_seconds = horizon;
            anyhow::Ok(model)
        };
        let params = Params {
            pair: pair.to_string(), timestamp: asof_ns, data_valid: reasons.is_empty(), reasons: reasons.clone(),
            research_observed_windows: gap_aware, gamma_usdc: GAMMA_USDC,
            data_start, data_end, trade_data_end, expires_at: grid_end.min(trade_data_end) + 30 * MINUTE,
            rejected_clocks: rejected_clocks.clone(), coverage, observed_price_seconds: observed as i64 * SAMPLE_SECONDS,
            intensity_coverage: windows.coverage, observed_exposure_seconds: windows.start_ns.len() as i64 * STEP,
            market: market.clone(), reference_mid: last.mid, quantity, volatility: volatility.clone(),
            intensity: Sides { bid: side(&windows.bid_depth, 1.0)?, ask: side(&windows.ask_depth, -1.0)? }, funding_rate,
        };
        if params.data_valid {
            validate(&params, pair, asof_ns, gap_aware)?;
        }
        Ok(params)
    }).collect())
}

/// `estimate` on the hub archive: the 24 h before `asof_ns`.
pub fn estimate_hub(hub: &Hub, coin: &str, asof_ns: i64, stake: f64) -> Result<Params> {
    let (start_ms, end_ms) = ((asof_ns - DAY) / 1_000_000, asof_ns / 1_000_000);
    let tops: Vec<Top> = hub.books(coin, start_ms, end_ms)?.iter().map(Top::from).collect();
    let inputs = Inputs { tops: &tops, trades: &hub.trades(coin, start_ms, end_ms)?,
                          contexts: &hub.contexts(coin, end_ms - 600_000, end_ms)?, market: &hub.market(coin, asof_ns)? };
    estimate(&format!("{coin}/USDC:USDC"), &inputs, asof_ns, stake, false)
}

fn number(value: f64, name: &str, strict: bool) -> Result<f64> {
    ensure!(value.is_finite() && value >= 0.0 && !(strict && value == 0.0), "Invalid {name}");
    Ok(value)
}

/// Every gate a parameter set must pass before it may drive a decision at `now_ns`.
pub fn validate(p: &Params, pair: &str, now_ns: i64, gap_aware: bool) -> Result<()> {
    ensure!(p.pair == pair, "Wrong parameter market");
    if !p.data_valid {
        bail!("{}", if p.reasons.is_empty() { "Data/model invalid".to_string() } else { p.reasons.join("; ") });
    }
    ensure!(gap_aware || !p.research_observed_windows, "Gap-aware research parameters require explicit opt-in");
    let (start, end, calculated, expires, trades_end) = (p.data_start, p.data_end, p.timestamp, p.expires_at, p.trade_data_end);
    ensure!(start < end && end <= calculated && calculated <= now_ns + SECOND, "Invalid parameter chronology");
    ensure!(start <= trades_end && trades_end <= calculated, "Invalid trade chronology");
    ensure!(now_ns <= expires && expires <= end.min(trades_end) + 30 * MINUTE && expires > calculated, "Expired parameters");
    let coverage = number(p.coverage, "coverage", false)?;
    ensure!(coverage <= 1.0 && end - start >= 6 * HOUR && (gap_aware || coverage >= MIN_COVERAGE), "Insufficient data coverage");
    ensure!(!gap_aware || p.observed_price_seconds.min(p.observed_exposure_seconds) >= 6 * 3600, "Need six observed hours for gap-aware research");
    let market = &p.market;
    ensure!(market.symbol == pair && market.sz_decimals <= 6, "Invalid market precision");
    for (value, name) in [(market.maker_fee, "maker_fee"), (market.taker_fee, "taker_fee"),
                          (market.min_notional, "min_notional"), (market.min_amount, "min_amount")] {
        number(value, name, false)?;
    }
    ensure!(market.maker_fee.max(market.taker_fee) < 0.01, "Invalid fee units");
    ensure!((0..=DAY).contains(&(now_ns - market.timestamp)), "Stale market metadata");
    number(p.gamma_usdc, "gamma_usdc", true)?;
    number(p.quantity, "quantity", true)?;
    number(p.reference_mid, "reference_mid", true)?;
    number(p.funding_rate.abs(), "funding_rate", false)?;
    let curve = &p.volatility.cumulative_log_variance;
    ensure!(p.volatility.sample_seconds == SAMPLE_SECONDS && curve.len() as i64 >= 2 * HORIZON / SAMPLE_SECONDS + 1,
            "Incomplete forecast horizon");
    ensure!(curve.iter().all(|c| c.is_finite()) && curve[0] == 0.0 && curve.windows(2).all(|w| w[1] >= w[0]),
            "Invalid cumulative variance");
    ensure!((0..=5 * SECOND).contains(&(end - p.volatility.origin)), "Variance forecast origin differs from data cutoff");
    ensure!(expires <= p.volatility.origin + HORIZON * SECOND, "Expiry exceeds the supported forecast");
    for (model, name) in [(&p.intensity.bid, "bid"), (&p.intensity.ask, "ask")] {
        for (value, key) in [(model.a, "A"), (model.k, "k"), (model.min_delta, "min_delta"), (model.max_delta, "max_delta")] {
            number(value, &format!("{name}.{key}"), true)?;
        }
        ensure!(model.max_delta >= model.min_delta && model.windows >= 1000 && model.crossings >= 30, "Unsupported intensity fit");
        ensure!(model.quantity == p.quantity, "Intensity calibration quantity mismatch");
        let (grid, values) = (&model.markout.delta, &model.markout.value);
        ensure!(!grid.is_empty() && grid.len() == values.len()
                && grid.iter().chain(values).all(|x| x.is_finite()) && grid.windows(2).all(|w| w[1] > w[0])
                && grid[0] <= model.min_delta + 1e-12 && grid[grid.len() - 1] >= model.max_delta - 1e-12,
                "Markout must cover the supported quote distances");
    }
    Ok(())
}
