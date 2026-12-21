//! The dry-run grid: simulated accounts (parameter cells x execution scenarios) on a short
//! list of coins, advanced through hub data.
//!
//! There is one path, `CoinRun::advance`. A backtest calls it up to a date; the follower
//! calls it up to what the hub has published. Both build the same tapes, so they produce
//! the same ledgers. Accounts are independent counterfactuals: they share the market, not
//! a queue, and move no prices.
//!
//! Conventions: causal refits every 15 min, usable 15 s after their cutoff; every account
//! is liquidated at 00:00 UTC, so days are independent blocks; gamma for a rho cell is
//! fixed per coin and day from the realized volatility of the 7 days before.
use std::collections::{BTreeMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use anyhow::{Context, Result};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use serde_json::json;

use crate::calib::day::median;
use crate::calib::grid::Top;
use crate::calib::params::{estimate_variants, Inputs, Params, HORIZON, STEP};
use crate::data::hub::{Book, Ctx, Hub, Trade};
use crate::model::quote::{gamma_for, risk_ratio, Policy, STAKE};
use crate::sim::account::{run, Account, Config, Latency, Queue, Strategy};
use crate::sim::tape::{prepare, FundingSource, Market, Schedule, Span, LATE};
use crate::store::journal::Journal;
use crate::store::obs::ObsStore;
use crate::time::{floor_to, DAY, HOUR, MINUTE, SECOND};

const REFIT: i64 = 15 * MINUTE;
/// A refit becomes usable this long after its data cutoff.
const PUBLISH_DELAY: i64 = 15 * SECOND;
/// Days of realized volatility behind a day's rho-to-gamma conversion, and how many of
/// them must be observed.
const SIGMA_DAYS: i64 = 7;
const SIGMA_MIN_DAYS: usize = 3;

/// Journal lines: (table, one JSON object).
pub type Lines = Vec<(&'static str, String)>;
/// Archive rows kept behind the cursor for the tape (late receipts, clock skew).
const TAIL: i64 = 5 * SECOND;

fn default_gamma() -> f64 { crate::calib::params::GAMMA_USDC }
fn default_planning() -> i64 { HORIZON }
fn default_lock() -> i64 { 900 }

/// One parameter set of the Avellaneda–Stoikov policy.
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
pub struct Cell {
    pub name: String,
    /// Risk ratio (see `model::quote::risk_ratio`); gamma is derived per coin and day.
    /// Absent: `gamma_usdc` is used as is.
    #[serde(default)]
    pub rho: Option<f64>,
    #[serde(default = "default_gamma")]
    pub gamma_usdc: f64,
    #[serde(default = "default_planning")]
    pub planning_seconds: i64,
    /// Seconds after a fill at which its value is marked; absent = no markout term.
    pub markout_seconds: Option<i64>,
    #[serde(default = "default_lock")]
    pub lock_seconds: i64,
    #[serde(default)]
    pub keep_unchanged: bool,
    /// `Config::shorts`: the two-sided policy, long or short one position.
    #[serde(default)]
    pub shorts: bool,
}

/// How orders meet the market: a robustness axis, not a hypothesis.
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
pub struct Scenario {
    pub name: String,
    pub queue: Queue,
    pub latency: Latency,
    /// `Config::book_fills`: an order the book came through is taken as hit.
    pub book_fills: bool,
}

#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
pub struct Spec {
    pub coins: Vec<String>,
    /// First UTC day, `YYYY-MM-DD`.
    pub start: String,
    /// UTC day the grid was created. Days from here on were unknown when its coins and
    /// cells were chosen: they are the forward test, the earlier ones a backtest.
    pub created: String,
    pub stake: f64,
    /// Permanent account stop as a fraction of peak equity. Older grids used 10 USDC.
    pub drawdown_fraction: Option<f64>,
    pub cells: Vec<Cell>,
    pub scenarios: Vec<Scenario>,
}

impl Spec {
    /// One factor at a time around the reference cell (gamma 2, 30-min horizon, 15-s
    /// markout, 15-min re-entry lock, cancel/replace), under three execution assumptions
    /// at two measured latencies. Neighbours differ by one assumption:
    ///   pessimistic  back of the queue; hit whenever the book comes through the order
    ///   central      PowerProb(2) queue; filled by prints only (the Python replay's rule)
    ///   optimistic   front of the queue; prints only
    /// `shorts`: every cell runs the two-sided policy instead of the flat/long one.
    pub fn default_grid(coins: Vec<String>, start: &str, shorts: bool) -> Self {
        let base = Cell { name: "base".into(), rho: None, gamma_usdc: default_gamma(), planning_seconds: HORIZON,
                          markout_seconds: Some(STEP), lock_seconds: 900, keep_unchanged: false, shorts };
        let cell = |name: &str, change: &dyn Fn(&mut Cell)| { let mut c = Cell { name: name.into(), ..base.clone() }; change(&mut c); c };
        let cells = vec![
            base.clone(),
            cell("rho0.1", &|c| c.rho = Some(0.1)),
            cell("rho1", &|c| c.rho = Some(1.0)),
            cell("rho10", &|c| c.rho = Some(10.0)),
            cell("plan10m", &|c| c.planning_seconds = 600),
            // Ceiling: the planner has no holding-age state, so above 30 min it plans past
            // the 30-min liquidation the account still enforces.
            cell("plan60m", &|c| c.planning_seconds = 3600),
            cell("markout60s", &|c| c.markout_seconds = Some(60)),
            cell("markout300s", &|c| c.markout_seconds = Some(300)),
            cell("no_markout", &|c| c.markout_seconds = None),
            cell("no_lock", &|c| c.lock_seconds = STEP),
            cell("keep_quote", &|c| c.keep_unchanged = true),
        ];
        // Latency of real Hyperliquid orders sent by the sibling XEMM bot (its CALIBRATION.md).
        // Tokyo: 20 IOCs filled 439-606 ms after send, p50 518 ms; that range is about
        // +-1.9 sigma of 20 draws, so sigma = ln(606/439)/3.7 = 0.09. This PC: about 950 ms
        // per action; its spread was not measured, 0.25 is an assumption.
        let latencies = [("tokyo", Latency::LogNormal { median: 0.52, sigma: 0.09 }), ("windows", Latency::LogNormal { median: 0.95, sigma: 0.25 })];
        let queues = [("pessimistic", Queue::RiskAverse, true), ("central", Queue::PowerProb(2.0), false), ("optimistic", Queue::FrontOfQueue, false)];
        let scenarios = queues.iter().flat_map(|(q, queue, book_fills)| latencies.iter().map(move |(l, latency)|
            Scenario { name: format!("{q}_{l}"), queue: *queue, latency: *latency, book_fills: *book_fills })).collect();
        Self { coins, start: start.into(), created: crate::time::format_day(crate::time::now_ns()), stake: STAKE,
               drawdown_fraction: shorts.then_some(0.30), cells, scenarios }
    }

    /// Distinct markout horizons; index 0 is always the 15-s reference.
    fn horizons(&self) -> Vec<i64> {
        let mut horizons = vec![STEP];
        for h in self.cells.iter().filter_map(|c| c.markout_seconds) {
            if !horizons.contains(&h) {
                horizons.push(h);
            }
        }
        horizons
    }

    fn config(&self, coin: &str, cell: &Cell, scenario: &Scenario) -> Config {
        let horizons = self.horizons();
        let policy = Policy { gamma_usdc: cell.gamma_usdc, planning_seconds: cell.planning_seconds, markout: cell.markout_seconds.is_some(),
                              lock_seconds: cell.lock_seconds, stake: self.stake };
        // FNV-1a of the account's name: each account draws its own latencies, reproducibly.
        let seed = format!("{coin}/{}/{}", cell.name, scenario.name).bytes().fold(0xcbf2_9ce4_8422_2325u64, |h, b| (h ^ u64::from(b)).wrapping_mul(0x100_0000_01b3));
        Config { strategy: Strategy::Model(policy), variant: cell.markout_seconds.map_or(0, |h| horizons.iter().position(|x| *x == h).unwrap_or(0)),
                 latency: scenario.latency, queue: scenario.queue, post_only: true, book_fills: scenario.book_fills,
                 post_only_exits: true, keep_unchanged: cell.keep_unchanged, trial_days: None,
                 drawdown_fraction: self.drawdown_fraction, seed, shorts: cell.shorts }
    }
}

/// One account's results for one UTC day (it starts and ends the day flat).
#[derive(Serialize, Deserialize, Clone, Debug, Default, PartialEq)]
pub struct Day {
    pub day_ns: i64,
    /// Sum of round-trip P&L, USDC; `observable` leaves out trips a capture gap touched.
    pub pnl: f64,
    pub observable_pnl: f64,
    pub trips: u32,
    pub observable_trips: u32,
    pub fills: u32,
    pub maker_fills: u32,
    /// The day's two best round trips: an edge should survive without its best trips.
    #[serde(default)]
    pub best_trips: Vec<f64>,
    /// Share of the day's decision instants at which the coin had a current book. A day
    /// the capture was down is a day of zero P&L that observed nothing.
    #[serde(default)]
    pub observed: f64,
}

#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct Slot {
    pub cell: usize,
    pub scenario: usize,
    pub today: Day,
    pub history: Vec<Day>,
}

/// Everything of one coin that survives a restart.
#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct CoinState {
    pub coin: String,
    /// Tape processed up to here (exclusive).
    pub cursor_ns: i64,
    pub market: Market,
    pub accounts: Vec<Account>,
    pub slots: Vec<Slot>,
    /// Median realized daily volatility of the 7 days before `sigma_day_ns`, and the maker
    /// fee at its start; either may be unknown, and rho cells then sit that day out.
    pub sigma_ref: Option<f64>,
    pub maker_fee: Option<f64>,
    pub sigma_day_ns: i64,
    /// Latest refit per markout horizon, for the report.
    pub refits: Vec<Option<serde_json::Value>>,
    /// Tape events so far, and how many took effect late (see `sim::tape::LATE`).
    pub events: u64,
    pub late: u64,
    /// Decision instants of the open day, and how many had a current book.
    #[serde(default)]
    pub instants: (u32, u32),
}

/// Archive rows in memory: 24 h of tops and trades for refits, a short tail of full books.
#[derive(Default)]
struct Window {
    books: Vec<Book>,
    tops: Vec<Top>,
    trades: Vec<Trade>,
    contexts: Vec<Ctx>,
    seen: HashSet<(i64, u64)>,
    loaded_ns: i64,
}

impl Window {
    /// Make sure every row received before `need_ns` is in memory; read ahead to `limit_ns`
    /// (rows known to be published) at most an hour at a time. Books older than
    /// `books_from_ns` are kept as tops only. A failed read changes nothing.
    fn ensure(&mut self, hub: &Hub, coin: &str, need_ns: i64, limit_ns: i64, books_from_ns: i64) -> Result<()> {
        let hub = hub.by_receipt();
        while self.loaded_ns < need_ns {
            let until = need_ns.max(limit_ns.min(floor_to(self.loaded_ns, HOUR) + HOUR));
            let (from_ms, to_ms, fresh) = (self.loaded_ns / 1_000_000, (until + 999_999) / 1_000_000, self.loaded_ns..until);
            let (books, trades, contexts) = (hub.books(coin, from_ms, to_ms)?, hub.trades(coin, from_ms, to_ms)?, hub.contexts(coin, from_ms, to_ms)?);
            for book in books.into_iter().filter(|b| fresh.contains(&b.received_ns)) {
                self.tops.push(Top::from(&book));
                if book.received_ns >= books_from_ns {
                    self.books.push(book);
                }
            }
            // The venue re-sends recent trades on reconnect: the first receipt counts.
            for trade in trades.into_iter().filter(|t| fresh.contains(&t.received_ns)) {
                if self.seen.insert((trade.exchange_ms, trade.tid)) {
                    self.trades.push(trade);
                }
            }
            self.contexts.extend(contexts.into_iter().filter(|c| fresh.contains(&c.received_ns)));
            self.loaded_ns = until;
        }
        Ok(())
    }

    fn trim(&mut self, cursor_ns: i64) {
        let old = cursor_ns - DAY - HOUR;
        self.books.retain(|b| b.received_ns >= cursor_ns - TAIL);
        self.tops.retain(|t| t.received_ns >= old);
        self.trades.retain(|t| t.received_ns >= old);
        self.contexts.retain(|c| c.received_ns >= cursor_ns - 15 * MINUTE);
        self.seen.retain(|(ms, _)| *ms >= old / 1_000_000);
    }
}

pub struct CoinRun {
    pub state: CoinState,
    window: Window,
    /// The market definition known at the start of an hour, if the archive had one.
    market: Option<(i64, Option<crate::data::hub::Market>)>,
}

/// Realized daily volatility of log returns from one day of one-second mids (5-s returns
/// between observed neighbours only).
fn realized_sigma(mid: &[f64]) -> Option<f64> {
    let squares: Vec<f64> = mid.chunks(5).map(|c| c[0]).collect::<Vec<_>>().windows(2)
        .filter(|w| w[0] > 0.0 && w[1] > 0.0).map(|w| (w[1] / w[0]).ln().powi(2)).collect();
    (squares.len() >= 1000).then(|| (squares.iter().sum::<f64>() / squares.len() as f64 * 17_280.0).sqrt())
}

impl CoinRun {
    pub fn new(spec: &Spec, coin: &str, start_ns: i64) -> Self {
        let mut state = CoinState { coin: coin.into(), cursor_ns: start_ns, market: Market::new(&format!("{coin}/USDC:USDC"), spec.horizons().len()),
                                    accounts: Vec::new(), slots: Vec::new(), sigma_ref: None, maker_fee: None, sigma_day_ns: i64::MIN,
                                    refits: vec![None; spec.horizons().len()], events: 0, late: 0, instants: (0, 0) };
        for (c, cell) in spec.cells.iter().enumerate() {
            for (s, scenario) in spec.scenarios.iter().enumerate() {
                state.accounts.push(Account::new(spec.config(coin, cell, scenario)));
                state.slots.push(Slot { cell: c, scenario: s, today: Day { day_ns: floor_to(start_ns, DAY), ..Day::default() },
                                        history: Vec::new() });
            }
        }
        Self::resume(state)
    }

    pub fn resume(state: CoinState) -> Self {
        let window = Window { loaded_ns: state.cursor_ns - DAY - HOUR, ..Window::default() };
        Self { state, window, market: None }
    }

    /// A new UTC day: fix the reference volatility and every rho cell's gamma. A rho cell
    /// without both sits the day out rather than trade at some other gamma under its name.
    /// A day the archive lacks is skipped; a failed read is an error, before anything changes.
    fn new_day(&mut self, hub: &Hub, store: &ObsStore, spec: &Spec, day_ns: i64, lines: &mut Lines) -> Result<()> {
        let state = &mut self.state;
        let mut sigmas = Vec::new();
        for back in 1..=SIGMA_DAYS {
            sigmas.extend(store.day(hub, &state.coin, day_ns - back * DAY)?.and_then(|obs| realized_sigma(&obs.mid)));
        }
        let maker_fee = hub.market_known(&state.coin, day_ns)?.map(|market| market.maker_fee);
        (state.sigma_ref, state.maker_fee, state.sigma_day_ns) = ((sigmas.len() >= SIGMA_MIN_DAYS).then(|| median(sigmas)), maker_fee, day_ns);
        for (account, slot) in state.accounts.iter_mut().zip(&state.slots) {
            let cell = &spec.cells[slot.cell];
            let Strategy::Model(policy) = &mut account.cfg.strategy else { continue };
            if let Some(rho) = cell.rho {
                // rho = gamma q P V(T) / (2 f), with q P = the stake (the lot rounds it down
                // a little) and V(T) = sigma^2 T / day.
                let gamma = state.sigma_ref.zip(state.maker_fee)
                    .map(|(sigma, fee)| gamma_for(rho, spec.stake, 1.0, sigma * sigma * cell.planning_seconds as f64 / 86_400.0, fee))
                    .filter(|gamma| gamma.is_finite() && *gamma > 0.0); // a market that did not move, or no fee
                // A paused account keeps its last gamma, unused: the checkpoint is JSON, which has no NaN.
                (policy.gamma_usdc, account.paused) = (gamma.unwrap_or(policy.gamma_usdc), gamma.is_none());
            }
            if slot.scenario == 0 {
                lines.push(("days", json!({"coin": state.coin, "day_ns": day_ns, "cell": cell.name, "rho": cell.rho,
                                           "gamma_usdc": (!account.paused).then_some(policy.gamma_usdc),
                                           "paused": account.paused, "sigma_ref": state.sigma_ref, "maker_fee": state.maker_fee}).to_string()));
            }
        }
        Ok(())
    }

    /// Refits whose publication falls in `[from, to)`: one schedule per markout horizon.
    /// A failed archive read is an error, before anything is recorded, so the span is retried.
    fn refit(&mut self, hub: &Hub, spec: &Spec, from: i64, to: i64, lines: &mut Lines) -> Result<(Vec<Schedule>, Vec<i64>)> {
        let (horizons, state) = (spec.horizons(), &mut self.state);
        let mut schedules: Vec<Schedule> = vec![Vec::new(); horizons.len()];
        let mut published = Vec::new();
        let first = floor_to(from - PUBLISH_DELAY + REFIT - 1, REFIT);
        for cutoff in (0..).map(|i| first + i * REFIT).take_while(|c| c + PUBLISH_DELAY < to) {
            // Precision and fees as known when the cutoff's hour began: one archive lookup
            // an hour instead of one a refit, and the same answer however spans are cut.
            let hour = floor_to(cutoff, HOUR);
            if self.market.as_ref().is_none_or(|(known, _)| *known != hour) {
                self.market = Some((hour, hub.market_known(&state.coin, hour)?));
            }
            let estimates = match &self.market.as_ref().expect("set above").1 {
                Some(market) => estimate_variants(&state.market.pair, &Inputs { tops: &self.window.tops, trades: &self.window.trades,
                                                                                contexts: &self.window.contexts, market },
                                                  cutoff, spec.stake, true, &horizons),
                None => Err(anyhow::anyhow!("No market metadata known at the start of the hour")),
            };
            published.push(cutoff + PUBLISH_DELAY);
            for (v, horizon) in horizons.iter().enumerate() {
                let estimate = match &estimates {
                    Ok(variants) => variants[v].as_ref().map_err(|e| format!("{e:#}")),
                    Err(e) => Err(format!("{e:#}")),
                };
                let row = match &estimate {
                    Ok(p) => {
                        let (tick, variance) = (p.intensity.bid.min_delta, p.volatility.cumulative_log_variance.get(360).copied().unwrap_or(f64::NAN));
                        let bp = 1e4 / p.reference_mid;
                        json!({"coin": state.coin, "time_ns": cutoff, "markout_seconds": horizon, "valid": p.data_valid, "reason": p.reasons.join("; "),
                               "mid": p.reference_mid, "tick_bp": tick * bp, "sigma_daily": p.volatility.sigma_daily, "coverage": p.coverage,
                               "a_bid": p.intensity.bid.a, "k_bid": p.intensity.bid.k, "a_ask": p.intensity.ask.a, "k_ask": p.intensity.ask.k,
                               // Scale: fills per 15-s step at zero distance, and decay per tick.
                               "a_step_bid": p.intensity.bid.a * STEP as f64, "k_tick_bid": p.intensity.bid.k * tick,
                               "a_step_ask": p.intensity.ask.a * STEP as f64, "k_tick_ask": p.intensity.ask.k * tick,
                               "rmse_bid": p.intensity.bid.probability_rmse, "rmse_ask": p.intensity.ask.probability_rmse,
                               "max_delta_bid_bp": p.intensity.bid.max_delta * bp, "max_delta_ask_bp": p.intensity.ask.max_delta * bp,
                               "markout_touch_bid_bp": p.intensity.bid.markout.value[0] * bp, "markout_touch_ask_bp": p.intensity.ask.markout.value[0] * bp,
                               "crossings_bid": p.intensity.bid.crossings, "crossings_ask": p.intensity.ask.crossings,
                               "rho_gamma2": risk_ratio(2.0, p.quantity, p.reference_mid, variance, p.market.maker_fee), "funding_rate": p.funding_rate})
                    }
                    Err(reason) => json!({"coin": state.coin, "time_ns": cutoff, "markout_seconds": horizon, "valid": false, "reason": reason}),
                };
                lines.push(("calibration", row.to_string()));
                state.refits[v] = Some(row);
                schedules[v].push(estimate.ok().map(|p| Arc::new(Params { timestamp: cutoff + PUBLISH_DELAY, ..p.clone() })));
            }
        }
        Ok((schedules, published))
    }

    /// Advance the coin's accounts to `target_ns`. Every archive row received before
    /// `target_ns + LATE` must be published; `published_ns` says how far reading may go.
    /// Returns the journal lines of what was done, also when a later part failed: the
    /// state and the lines always describe the same spans.
    pub fn advance(&mut self, hub: &Hub, store: &ObsStore, spec: &Spec, target_ns: i64, published_ns: i64) -> (Lines, Result<()>) {
        let mut lines = Vec::new();
        while self.state.cursor_ns < target_ns {
            let end = target_ns.min(floor_to(self.state.cursor_ns, REFIT) + REFIT);
            if let Err(error) = self.span(hub, store, spec, end, published_ns, &mut lines) {
                return (lines, Err(error));
            }
        }
        (lines, Ok(()))
    }

    /// One span of at most 15 minutes. Reading the archive is the only step that can fail,
    /// and it comes before the market or any account moves. (A span holds at most one
    /// refit, so a failed read there has recorded nothing of it.)
    fn span(&mut self, hub: &Hub, store: &ObsStore, spec: &Spec, end: i64, published_ns: i64, lines: &mut Lines) -> Result<()> {
        let cursor = self.state.cursor_ns;
        self.window.ensure(hub, &self.state.coin, end + LATE, published_ns, cursor - TAIL)?;
        if self.state.sigma_day_ns != floor_to(cursor, DAY) {
            self.new_day(hub, store, spec, floor_to(cursor, DAY), lines)?;
        }
        let (schedules, published) = self.refit(hub, spec, cursor, end, lines)?;
        let (state, window) = (&mut self.state, &self.window);
        let recent = window.trades.partition_point(|t| t.received_ns < cursor - TAIL);
        let span = Span { start_ns: cursor, end_ns: end, seed: state.market.physical.is_none(), terminal: end % DAY == 0,
                          funding: FundingSource::Context(&window.contexts), reference: false,
                          previous_book_ns: state.market.physical.and_then(|b| b.exchange_ms).map(|ms| ms * 1_000_000) };
        let tape = prepare(&window.books, &window.trades[recent..], schedules, &published, &span);
        let (instants, seen) = run(&mut state.market, &mut state.accounts, &tape);
        (state.cursor_ns, state.events, state.late) = (end, state.events + tape.events.len() as u64, state.late + tape.late as u64);
        state.instants = (state.instants.0 + instants, state.instants.1 + seen);
        let observed = f64::from(state.instants.1) / f64::from(state.instants.0.max(1));
        if end % DAY == 0 {
            state.instants = (0, 0);
        }

        let coin = &state.coin;
        for (account, slot) in state.accounts.iter_mut().zip(&mut state.slots) {
            let (cell, scenario) = (&spec.cells[slot.cell].name, &spec.scenarios[slot.scenario].name);
            for fill in account.fills.drain(..) {
                slot.today.fills += 1;
                slot.today.maker_fills += u32::from(fill.maker);
                lines.push(("fills", json!({"coin": coin, "cell": cell, "scenario": scenario, "time_ns": fill.time_ns, "buy": fill.buy,
                                            "quantity": fill.quantity, "price": fill.price, "fee": fill.fee, "maker": fill.maker, "book": fill.book}).to_string()));
            }
            for cycle in account.cycles.drain(..) {
                slot.today.pnl += cycle.pnl;
                slot.today.trips += 1;
                if cycle.observable {
                    slot.today.observable_pnl += cycle.pnl;
                    slot.today.observable_trips += 1;
                }
                slot.today.best_trips.push(cycle.pnl);
                slot.today.best_trips.sort_by(|a, b| b.total_cmp(a));
                slot.today.best_trips.truncate(2);
                lines.push(("cycles", json!({"coin": coin, "cell": cell, "scenario": scenario, "entry_ns": cycle.entry_ns, "exit_ns": cycle.exit_ns,
                                             "pnl": cycle.pnl, "observable": cycle.observable}).to_string()));
            }
            if end % REFIT == 0 {
                lines.push(("equity", json!({"coin": coin, "cell": cell, "scenario": scenario, "time_ns": end, "cash": account.cash,
                    "liquidation_pnl": account.liquidation_pnl, "quantity": account.quantity, "fees": account.fees, "funding": account.funding_paid,
                    "max_drawdown": account.max_drawdown, "placed": account.placed, "cancelled": account.cancelled, "rejected": account.rejected,
                    "gaps": account.gap_events, "swept": account.swept, "undecided": account.undecided,
                    // Text also when empty: a column of nulls would be typed as numbers that day.
                    "stopped": account.trial.stopped.as_deref().unwrap_or("")}).to_string()));
            }
            if end % DAY == 0 {
                // A day an account could not trade (stopped earlier, or paused) is not an observation of its rule.
                let day = Day { observed, ..std::mem::replace(&mut slot.today, Day { day_ns: end, ..Day::default() }) };
                if day.fills > 0 || !(account.paused || account.trial.stopped.is_some()) {
                    slot.history.push(day);
                }
            }
        }
        self.window.trim(end);
        Ok(())
    }
}

/// The grid on disk: `spec.json` (frozen once written), `state.json` (checkpoint),
/// `status.json` (health), `journal/` and the tables built from it.
pub struct Grid {
    pub dir: PathBuf,
    pub spec: Spec,
    pub coins: Vec<CoinRun>,
    journal: Journal,
    /// Held while this process advances the grid: a second writer would fork the ledger.
    _lock: std::fs::File,
}

/// The grid as a reader sees it: its specification and last checkpoint. Takes no lock
/// and changes nothing, so it is safe beside the running service.
pub fn read(dir: &Path) -> Result<(Spec, Vec<CoinState>)> {
    let text = |name: &str| std::fs::read_to_string(dir.join(name)).with_context(|| dir.join(name).display().to_string());
    let checkpoint: Checkpoint = serde_json::from_str(&text("state.json")?).context("state.json")?;
    Ok((serde_json::from_str(&text("spec.json")?).context("spec.json")?, checkpoint.coins))
}

#[derive(Serialize, Deserialize)]
struct Checkpoint {
    coins: Vec<CoinState>,
    /// Length of each open journal file when this checkpoint was taken.
    journal: BTreeMap<String, u64>,
}

pub fn write_atomic(path: &Path, text: &str) -> Result<()> {
    let partial = path.with_extension("tmp");
    std::fs::write(&partial, text)?;
    std::fs::File::open(&partial)?.sync_all()?;
    std::fs::rename(&partial, path).with_context(|| path.display().to_string())?;
    sync_directory(path);
    Ok(())
}

/// Make a rename or a new file in `path`'s directory durable. Best effort: not every
/// file system (a Windows bind mount) lets a directory be synced.
pub fn sync_directory(path: &Path) {
    let _ = path.parent().and_then(|parent| std::fs::File::open(parent).ok()).map(|directory| directory.sync_all());
}

impl Grid {
    /// Open the grid in `dir`, creating it from `spec` when new. An existing grid keeps
    /// its own spec: changing cells mid-run would be a different experiment.
    pub fn open(dir: &Path, spec: Option<Spec>) -> Result<Self> {
        std::fs::create_dir_all(dir)?;
        let lock = std::fs::File::create(dir.join("lock"))?;
        lock.try_lock().map_err(|_| anyhow::anyhow!("{}: another process is advancing this grid", dir.display()))?;
        let spec_path = dir.join("spec.json");
        let spec = if spec_path.is_file() {
            let existing: Spec = serde_json::from_str(&std::fs::read_to_string(&spec_path)?).context("spec.json")?;
            anyhow::ensure!(spec.is_none_or(|wanted| Spec { created: existing.created.clone(), ..wanted } == existing),
                            "{} holds a grid with another specification; use a new directory", dir.display());
            existing
        } else {
            let spec = spec.context("a new grid needs --coins and --from")?;
            if let Some(fraction) = spec.drawdown_fraction {
                anyhow::ensure!(fraction > 0.0 && fraction < 1.0, "drawdown_fraction must be between 0 and 1, exclusive");
                anyhow::ensure!(spec.cells.iter().all(|cell| cell.shorts), "flat/long cells require the fixed reference stop");
            }
            // Accounts are named coin/cell/scenario; a name used twice would write two ledgers under one.
            for names in [spec.coins.clone(), spec.cells.iter().map(|c| c.name.clone()).collect(), spec.scenarios.iter().map(|s| s.name.clone()).collect()] {
                anyhow::ensure!(names.iter().collect::<std::collections::HashSet<_>>().len() == names.len(), "the specification repeats a name: {names:?}");
            }
            write_atomic(&spec_path, &serde_json::to_string_pretty(&spec)?)?;
            spec
        };
        let state_path = dir.join("state.json");
        let (coins, offsets) = if state_path.is_file() {
            let checkpoint: Checkpoint = serde_json::from_str(&std::fs::read_to_string(&state_path)?).context("state.json")?;
            anyhow::ensure!(checkpoint.coins.iter().flat_map(|c| &c.accounts).all(|a| a.cfg.drawdown_fraction == spec.drawdown_fraction),
                            "checkpoint drawdown stop differs from spec.json");
            (checkpoint.coins.into_iter().map(CoinRun::resume).collect(), checkpoint.journal)
        } else {
            let start = crate::time::parse_day(&spec.start)?;
            (spec.coins.iter().map(|coin| CoinRun::new(&spec, coin, start)).collect(), BTreeMap::new())
        };
        let journal = Journal::open(&dir.join("journal"), &dir.join("tables"), offsets)?;
        Ok(Self { dir: dir.into(), spec, coins, journal, _lock: lock })
    }

    /// Advance every coin towards its target (at most one day per call), append the
    /// results to the journal and checkpoint. `target(coin)` returns (target, published).
    /// Returns the coins that failed, with the reason; they keep what they completed and
    /// the others still advance. An error is a failure to write, and nothing was checkpointed.
    pub fn step(&mut self, hub: &Hub, store: &ObsStore, target: impl Fn(&str) -> Result<(i64, i64)> + Sync) -> Result<Vec<(String, String)>> {
        let spec = &self.spec;
        let results: Vec<_> = self.coins.par_iter_mut().map(|run| {
            let day = floor_to(run.state.cursor_ns, DAY);
            match target(&run.state.coin) {
                Ok((goal, published)) => { let (lines, result) = run.advance(hub, store, spec, goal.min(day + DAY), published); (day, lines, result) }
                Err(error) => (day, Vec::new(), Err(error)),
            }
        }).collect();
        let mut failures = Vec::new();
        for (run, (day, lines, result)) in self.coins.iter().zip(results) {
            for (table, line) in lines {
                self.journal.append(table, day, &line)?;
            }
            if let Err(error) = result {
                failures.push((run.state.coin.clone(), format!("{error:#}")));
            }
        }
        // Journal first, then the state that points into it: a crash between the two
        // leaves extra journal lines, which the next start truncates.
        let offsets = self.journal.sync()?;
        let checkpoint = Checkpoint { coins: self.states(), journal: offsets };
        write_atomic(&self.dir.join("state.json"), &serde_json::to_string(&checkpoint)?)?;
        let oldest = self.coins.iter().map(|run| floor_to(run.state.cursor_ns, DAY)).min().unwrap_or(0);
        self.journal.close_days_before(oldest)?;
        Ok(failures)
    }

    pub fn cursor(&self) -> i64 {
        self.coins.iter().map(|run| run.state.cursor_ns).min().unwrap_or(0)
    }

    pub fn states(&self) -> Vec<CoinState> {
        self.coins.iter().map(|run| run.state.clone()).collect()
    }
}

/// How far `coin` may advance now: everything received before the hub's publication
/// watermark is on disk, and observations may be up to `LATE` late.
pub fn live_target(hub: &Hub, coin: &str, now_ns: i64) -> Result<(i64, i64)> {
    // Nothing being written (the hub is down, or the coin left it): only what is hours old
    // is taken as final. Ceiling: assumes the hub's writer is never three hours behind.
    let published = hub.watermark(coin, "l2_fast")?.unwrap_or(now_ns - 3 * HOUR).min(now_ns);
    Ok((floor_to(published - LATE, SECOND), published))
}

