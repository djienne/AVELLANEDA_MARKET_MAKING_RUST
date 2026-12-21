//! What the grid has measured so far, and whether it is running as it should.
//!
//! One line per simulated account. The unit of evidence is the UTC day: every account is
//! flat at 00:00, so daily P&L values are separate observations of the same rule.
//! A cell is judged under the pessimistic queue at this PC's latency; the other scenarios
//! show how much of the result is the execution assumption.
//!
//! Only the forward test can make a candidate, and only under the judging scenario:
//! complete days after the day the grid was created, with a lower bound that allows for
//! every coin x cell being tried at once (Bonferroni). Earlier days, and the creation day
//! itself, were known when the coins and cells were chosen; their bound is description.
//! The page is read daily, which the bound does not allow for: a candidate is a reason to
//! freeze the rule and confirm it on later days with one decision.
use serde::{Deserialize, Serialize};

use super::grid::{CoinState, Day, Spec};
use super::screen::normal_isf;
use crate::sim::account::{Strategy, INITIAL_EQUITY, TRIAL_DRAWDOWN};
use crate::time::{format_iso, MINUTE};

/// The scenario a cell is judged under.
pub const JUDGE: &str = "pessimistic_windows";
/// A candidate needs this many days and round trips (the frozen-rule protocol).
const MIN_DAYS: usize = 14;
const MIN_TRIPS: u32 = 100;
/// A day counts towards those days when the coin had a current book at this share of its
/// decision instants. Darker days keep their P&L in the statistics (it leans to zero).
const MIN_OBSERVED: f64 = 0.9;

#[derive(Clone, Debug)]
pub struct Line {
    pub coin: String,
    pub cell: String,
    pub scenario: String,
    pub gamma_usdc: Option<f64>,
    /// Complete UTC days.
    pub days: usize,
    pub trips: u32,
    pub trips_per_day: f64,
    /// USDC since the start, every round trip; and only those no capture gap touched.
    pub net: f64,
    pub observable_net: f64,
    pub bp_per_trip: f64,
    /// Mean P&L per complete day and its one-sided 95 % bounds (Student t over days).
    pub mean_daily: f64,
    pub lower_daily: Option<f64>,
    pub upper_daily: Option<f64>,
    pub net_without_best_two: f64,
    /// Complete days after the grid's creation day (the forward test), their mean P&L and
    /// its one-sided lower bound at 5 % over all coin x cell lines.
    pub forward_days: usize,
    /// Those of them on which the market was observed (`MIN_OBSERVED`).
    pub forward_observed_days: usize,
    pub forward_mean_daily: f64,
    pub forward_lower_daily: Option<f64>,
    pub fees: f64,
    pub funding: f64,
    pub maker_share: f64,
    pub max_drawdown: f64,
    pub stopped: Option<String>,
    pub verdict: &'static str,
}

/// Upper-tail Student-t quantile for tail probability `p` (Cornish–Fisher expansion
/// around the normal quantile). At 5 %: 0.008 low at 2 degrees of freedom, within 0.002
/// of the tables from 3. At the family-wide tail used for candidates (5 % over 66 lines)
/// it is within 0.03 of the tables at 13 and 30 degrees of freedom.
pub fn student(p: f64, df: usize) -> f64 {
    let (z, v) = (normal_isf(p), df as f64);
    z + (z.powi(3) + z) / (4.0 * v) + (5.0 * z.powi(5) + 16.0 * z.powi(3) + 3.0 * z) / (96.0 * v * v)
        + (3.0 * z.powi(7) + 19.0 * z.powi(5) + 17.0 * z.powi(3) - 15.0 * z) / (384.0 * v.powi(3))
        + (79.0 * z.powi(9) + 776.0 * z.powi(7) + 1482.0 * z.powi(5) - 1920.0 * z.powi(3) - 945.0 * z) / (92_160.0 * v.powi(4))
}

/// Mean of daily values and the half-width of its one-sided bound at tail probability `p`.
fn daily(values: &[f64], p: f64) -> (f64, Option<f64>) {
    let n = values.len();
    let mean = if n > 0 { values.iter().sum::<f64>() / n as f64 } else { 0.0 };
    (mean, (n >= 3).then(|| student(p, n - 1) * (values.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / (n - 1) as f64 / n as f64).sqrt()))
}

/// Sum of the two best gains among the days' best round trips.
fn best_two(days: &[&Day]) -> f64 {
    let mut gains: Vec<f64> = days.iter().flat_map(|d| &d.best_trips).copied().filter(|pnl| *pnl > 0.0).collect();
    gains.sort_by(|a, b| b.total_cmp(a));
    gains.iter().take(2).sum()
}

/// The scenario cells are judged under: `JUDGE`, or the first one of a grid without it.
fn judge(spec: &Spec) -> &str {
    if spec.scenarios.iter().any(|s| s.name == JUDGE) { JUDGE } else { &spec.scenarios[0].name }
}

pub fn lines(spec: &Spec, coins: &[CoinState]) -> Vec<Line> {
    let mut out = Vec::new();
    let created = crate::time::parse_day(&spec.created).unwrap_or(i64::MAX);
    let family = (spec.coins.len() * spec.cells.len()).max(1) as f64;
    for state in coins {
        for (account, slot) in state.accounts.iter().zip(&state.slots) {
            let (cell, days) = (&spec.cells[slot.cell], slot.history.len());
            let all: Vec<&Day> = slot.history.iter().chain([&slot.today]).collect();
            let (trips, fills, maker): (u32, u32, u32) = all.iter().fold((0, 0, 0), |sum, d| (sum.0 + d.trips, sum.1 + d.fills, sum.2 + d.maker_fills));
            let (mean, half) = daily(&slot.history.iter().map(|d| d.pnl).collect::<Vec<_>>(), 0.05);
            let net: f64 = all.iter().map(|d| d.pnl).sum();
            let trips_per_day = if days > 0 { slot.history.iter().map(|d| d.trips).sum::<u32>() as f64 / days as f64 } else { 0.0 };
            // The forward test: complete days that began after the grid existed, every input from those days.
            let forward: Vec<&Day> = slot.history.iter().filter(|d| d.day_ns > created).collect();
            let (forward_mean, forward_half) = daily(&forward.iter().map(|d| d.pnl).collect::<Vec<_>>(), 0.05 / family);
            let forward_lower = forward_half.map(|h| forward_mean - h);
            // Trips a capture gap touched are not evidence: they count neither towards the number nor alone.
            let observed_days = forward.iter().filter(|d| d.observed >= MIN_OBSERVED).count();
            let candidate = spec.scenarios[slot.scenario].name == judge(spec)
                && observed_days >= MIN_DAYS && forward.iter().map(|d| d.observable_trips).sum::<u32>() >= MIN_TRIPS
                && forward_lower.is_some_and(|lower| lower > 0.0)
                && forward.iter().map(|d| d.pnl).sum::<f64>() - best_two(&forward) > 0.0
                && forward.iter().map(|d| d.observable_pnl).sum::<f64>() > 0.0;
            let verdict = if account.trial.stopped.is_some() { "stopped" }
                else if days == 0 { "starting" }
                else if candidate { "candidate" }
                else if trips_per_day < 1.0 { "abstains" }
                else if half.is_some_and(|h| mean + h < 0.0) { "negative" }
                else { "inconclusive" };
            out.push(Line {
                coin: state.coin.clone(), cell: cell.name.clone(), scenario: spec.scenarios[slot.scenario].name.clone(),
                gamma_usdc: match account.cfg.strategy { Strategy::Model(policy) if !account.paused => Some(policy.gamma_usdc), _ => None },
                days, trips, trips_per_day, net, observable_net: all.iter().map(|d| d.observable_pnl).sum(),
                bp_per_trip: if trips > 0 { net / f64::from(trips) / spec.stake * 1e4 } else { 0.0 },
                mean_daily: mean, lower_daily: half.map(|h| mean - h), upper_daily: half.map(|h| mean + h), net_without_best_two: net - best_two(&all),
                forward_days: forward.len(), forward_observed_days: observed_days, forward_mean_daily: forward_mean, forward_lower_daily: forward_lower,
                fees: account.fees, funding: account.funding_paid, maker_share: if fills > 0 { f64::from(maker) / f64::from(fills) } else { 0.0 },
                max_drawdown: account.max_drawdown, stopped: account.trial.stopped.clone(), verdict,
            });
        }
    }
    out
}

/// Is the service doing its job? Written at every step; `avmm health` and the Docker
/// health check read only this. A process that is up but reading a dead feed is not healthy.
#[derive(Serialize, Deserialize, Clone, Debug, Default)]
pub struct Status {
    pub heartbeat_ns: i64,
    /// Longer than this without a heartbeat means the service is stuck.
    pub max_silence_seconds: i64,
    /// What is wrong now, in words; empty when all is well.
    pub problems: Vec<String>,
    /// What is odd but does not stop the work (e.g. a coin whose calibration is invalid).
    pub notes: Vec<String>,
}

impl Status {
    /// Problems as seen at `now_ns`: the recorded ones, or silence.
    pub fn problems_at(&self, now_ns: i64) -> Vec<String> {
        let silent = (now_ns - self.heartbeat_ns) / 1_000_000_000;
        let mut problems = self.problems.clone();
        if silent > self.max_silence_seconds {
            problems.insert(0, format!("no heartbeat for {silent} s (limit {} s)", self.max_silence_seconds));
        }
        problems
    }
}

/// Health of the grid after a step. `advanced[i]`: market time coin `i` gained in the step;
/// a coin far behind is fine while it is catching up.
pub fn grid_status(coins: &[CoinState], now_ns: i64, failures: &[(String, String)], advanced: &[i64], max_lag_ns: i64) -> Status {
    let mut status = Status { heartbeat_ns: now_ns, max_silence_seconds: 300, ..Status::default() };
    for (coin, reason) in failures {
        status.problems.push(format!("{coin}: {reason}"));
    }
    for (state, gained) in coins.iter().zip(advanced) {
        let lag = now_ns - state.cursor_ns;
        if lag > max_lag_ns && *gained < 10 * MINUTE {
            status.problems.push(format!("{}: {} min behind the hub and not catching up", state.coin, lag / MINUTE));
        }
        let invalid: Vec<String> = state.refits.iter().flatten().filter(|r| r["valid"] != true)
            .map(|r| format!("{} s markout: {}", r["markout_seconds"], r["reason"].as_str().unwrap_or("invalid"))).collect();
        if !invalid.is_empty() {
            status.notes.push(format!("{}: calibration invalid ({})", state.coin, invalid.join("; ")));
        }
        if state.sigma_ref.is_none() || state.maker_fee.is_none() {
            status.notes.push(format!("{}: no reference volatility or fee today, rho cells sit out", state.coin));
        }
    }
    status
}

fn signed(value: f64) -> String {
    format!("{value:+.3}")
}

/// The report as text: health, then per coin the calibration scale and one row per cell.
pub fn text(spec: &Spec, coins: &[CoinState], status: &Status, now_ns: i64) -> String {
    let all = lines(spec, coins);
    let scenarios: Vec<&str> = spec.scenarios.iter().map(|s| s.name.as_str()).collect();
    let judge = judge(spec);
    let problems = status.problems_at(now_ns);
    let mut out = format!("Avellaneda-Stoikov dry-run grid, paper only     {}\n", format_iso(now_ns));
    out += &format!("{} coins x {} cells x {} scenarios, {} USDC per position, since {}; forward test from the day after {}\n", spec.coins.len(),
                    spec.cells.len(), scenarios.len(), spec.stake, spec.start, spec.created);
    let stop = spec.drawdown_fraction.map_or_else(|| format!("{TRIAL_DRAWDOWN} USDC"), |f| format!("{}%", f * 100.0));
    out += &format!("Initial equity {INITIAL_EQUITY} USDC per account. Permanent stop at {stop} drawdown from peak equity.\n\n");
    out += &format!("HEALTH: {}\n", if problems.is_empty() { "ok".to_string() } else { format!("{} PROBLEM(S)", problems.len()) });
    for problem in &problems {
        out += &format!("  ! {problem}\n");
    }
    for note in &status.notes {
        out += &format!("  - {note}\n");
    }
    for state in coins {
        // The same for every account of the coin: the share of each closed day with a current book.
        let observed: std::collections::BTreeMap<i64, f64> = state.slots.iter().flat_map(|slot| &slot.history).map(|day| (day.day_ns, day.observed)).collect();
        out += &format!("\n{}   through {}   {} of {} events late   market observed: {} of {} days under {:.0} %{}\n", state.coin, format_iso(state.cursor_ns),
                        state.late, state.events, observed.values().filter(|share| **share < MIN_OBSERVED).count(), observed.len(), MIN_OBSERVED * 100.0,
                        observed.values().next_back().map_or(String::new(), |share| format!(", the last one {:.1} %", share * 100.0)));
        if let Some(refit) = state.refits.first().and_then(Option::as_ref).filter(|r| r["valid"] == true) {
            let number = |key: &str| refit[key].as_f64().unwrap_or(f64::NAN);
            out += &format!("  scale: sigma {:.2} %/day (7-day reference {}), tick {:.2} bp, fills per 15 s at the touch {:.2} bid / {:.2} ask, decay per tick {:.3} / {:.3},\n         \
                             15-s markout at the touch {:+.2} / {:+.2} bp, fit error {:.3} / {:.3}, rho at gamma 2 = {:.2}\n",
                            number("sigma_daily") * 100.0, state.sigma_ref.map_or("unknown".into(), |s| format!("{:.2} %", s * 100.0)), number("tick_bp"),
                            number("a_step_bid"), number("a_step_ask"), number("k_tick_bid"), number("k_tick_ask"),
                            number("markout_touch_bid_bp"), number("markout_touch_ask_bp"), number("rmse_bid"), number("rmse_ask"), number("rho_gamma2"));
        }
        out += &format!("  {:12} {:>8} {:>5} {:>8} {:>8} {:>9} {:>9} {:>9} {:>14} {:>9} {:>6}  {:12} | net USDC by scenario: {}\n", "cell", "gamma", "days", "trips/d",
                        "bp/trip", "USDC/day", "low 95%", "no top 2", "forward/day (n)", "fwd low", "maker", "verdict", scenarios.join("  "));
        for cell in &spec.cells {
            let of = |scenario: &str| all.iter().find(|l| l.coin == state.coin && l.cell == cell.name && l.scenario == scenario);
            let Some(line) = of(judge) else { continue };
            out += &format!("  {:12} {:>8} {:>5} {:>8.1} {:>8.1} {:>9} {:>9} {:>9} {:>14} {:>9} {:>5.0}%  {:12} | {}\n", line.cell,
                            line.gamma_usdc.map_or("paused".into(), |g| format!("{g:.3}")), line.days, line.trips_per_day, line.bp_per_trip, signed(line.mean_daily),
                            line.lower_daily.map_or("-".into(), signed), signed(line.net_without_best_two),
                            format!("{} ({})", signed(line.forward_mean_daily), line.forward_days), line.forward_lower_daily.map_or("-".into(), signed),
                            line.maker_share * 100.0, line.verdict,
                            scenarios.iter().map(|s| of(s).map_or("-".into(), |l| format!("{:>+width$.2}", l.net, width = s.len()))).collect::<Vec<_>>().join("  "));
        }
    }
    out += &format!("\nJudged under {judge}. USDC/day and low 95% describe every complete UTC day (accounts are flat at 00:00);\n\
                     days an account was stopped or had no gamma are not counted. forward/day and fwd low use only days after the day the grid was\n\
                     created; fwd low is a one-sided bound at 5 % over all {} coin x cell lines together.\n\
                     candidate = under the judging scenario, on forward days alone: {MIN_DAYS}+ observed days, {MIN_TRIPS}+ round trips no capture gap touched,\n\
                     fwd low above 0, positive without the two best trips and on the untouched trips alone. It is a reason to freeze the rule and\n\
                     confirm it on later days, not to trade.\n\
                     abstains = under one round trip a day.\n", spec.coins.len() * spec.cells.len());
    out
}

pub fn csv(spec: &Spec, coins: &[CoinState]) -> String {
    let number = |value: Option<f64>| value.map_or(String::new(), |v| v.to_string());
    let mut out = "coin,cell,scenario,gamma_usdc,days,trips,trips_per_day,net,observable_net,bp_per_trip,mean_daily,lower_daily,upper_daily,\
                   net_without_best_two,forward_days,forward_observed_days,forward_mean_daily,forward_lower_daily,fees,funding,maker_share,max_drawdown,stopped,verdict\n".to_string();
    for l in lines(spec, coins) {
        out += &format!("{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{}\n", l.coin, l.cell, l.scenario, number(l.gamma_usdc), l.days, l.trips,
                        l.trips_per_day, l.net, l.observable_net, l.bp_per_trip, l.mean_daily, number(l.lower_daily), number(l.upper_daily),
                        l.net_without_best_two, l.forward_days, l.forward_observed_days, l.forward_mean_daily, number(l.forward_lower_daily), l.fees, l.funding, l.maker_share, l.max_drawdown,
                        l.stopped.unwrap_or_default(), l.verdict);
    }
    out
}

/// The text report as a page that reloads itself every minute.
pub fn html(text: &str) -> String {
    let escaped = text.replace('&', "&amp;").replace('<', "&lt;").replace('>', "&gt;");
    format!("<!doctype html><html lang=\"en\"><head><meta charset=\"utf-8\"><meta http-equiv=\"refresh\" content=\"60\">\
             <title>Avellaneda dry-run grid</title><style>body{{background:#111;color:#ddd;margin:1.5em}}pre{{font:13px/1.45 ui-monospace,Consolas,monospace}}</style>\
             </head><body><pre>{escaped}</pre></body></html>\n")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn student_quantiles_match_the_tables() {
        for (df, table) in [(3, 2.353), (5, 2.015), (13, 1.771), (30, 1.697), (1000, 1.646)] {
            assert!((student(0.05, df) - table).abs() < 0.002, "{df}: {} vs {table}", student(0.05, df));
        }
        assert!((student(0.05, 2) - 2.920).abs() < 0.01, "{}", student(0.05, 2));
        // The family-wide tail, 5 % over 66 lines (p = 0.00076): interpolating the tables
        // between p = 0.001 and 0.0005 gives 4.00 at 13 degrees of freedom and 3.49 at 30.
        let far = 0.05 / 66.0;
        assert!((student(far, 13) - 4.00).abs() < 0.03 && (student(far, 30) - 3.49).abs() < 0.03, "{} {}", student(far, 13), student(far, 30));
    }

    #[test]
    fn silence_is_a_problem() {
        let status = Status { heartbeat_ns: 0, max_silence_seconds: 300, problems: vec![], notes: vec![] };
        assert!(status.problems_at(299_000_000_000).is_empty());
        assert_eq!(status.problems_at(301_000_000_000), ["no heartbeat for 301 s (limit 300 s)"]);
    }
}
