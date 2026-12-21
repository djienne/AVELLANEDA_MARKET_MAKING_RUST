//! One simulated account on the paper exchange (port of `backtest.replay`, gap-aware).
//!
//! Fills come from public data, never from our own demand: a resting order fills from
//! prints at its price once the queue ahead is consumed, or from prints through its price,
//! always capped by the printed volume. Decisions see only books already received;
//! placements and cancellations take effect one latency later, and the old order stays
//! exposed until its cancellation does. Not modelled: our market impact, hidden liquidity,
//! self-trade prevention.
use std::collections::BTreeSet;

use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use super::tape::{Event, Kind, Market, Tape};
use crate::calib::grid::MAX_AGE;
use crate::calib::params::{validate, Params, HORIZON};
use crate::data::hub::Book;
use crate::model::quote::Policy;
use crate::model::two_sided::{close_out, decide, fixed_quote};
use crate::time::{DAY, SECOND};

/// Liquidate when the position is worth 1 % of its entry notional less than at entry.
pub const POSITION_STOP: f64 = 0.01;
/// Equity = this initial balance plus P&L if liquidated now, in USDC.
pub const INITIAL_EQUITY: f64 = 1000.0;
/// Fixed drawdown in USDC for the Python reference and older checkpoints.
pub const TRIAL_DRAWDOWN: f64 = 10.0;
const BOOK_GAP: &str = "Book gap during order/inventory exposure";

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub enum Strategy {
    Model(Policy),
    /// Reference without a model: a quote 5 bp from mid.
    FixedQuote,
}

/// How much of the displayed size at our price is ahead of us.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub enum Queue {
    /// Pessimistic (the reference): every cancellation is behind us unless the level
    /// shrinks below our estimate.
    RiskAverse,
    /// Cancellations hit the queue ahead with probability ahead^n / (ahead^n + behind^n).
    /// An uncalibrated prior between the two bounds.
    PowerProb(f64),
    /// Optimistic bound: we join at the front.
    FrontOfQueue,
}

/// Delay between a decision and its effect at the venue, seconds.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub enum Latency {
    Fixed(f64),
    LogNormal { median: f64, sigma: f64 },
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct Config {
    pub strategy: Strategy,
    /// Which calibration variant of the market this account reads.
    pub variant: usize,
    pub latency: Latency,
    pub queue: Queue,
    /// Entries are post-only (ALO): a bid that would cross at acceptance is rejected.
    pub post_only: bool,
    /// Passive exits are post-only too. The reference lets them cross as takers.
    pub post_only_exits: bool,
    /// A book that shows the other side at or through a resting order fills it. This is
    /// the pessimistic bound, not a fact: prints already fill such an order when a taker
    /// trades through it, so these extra fills need a counterparty the tape does not show
    /// (a repricing maker whose order is not post-only). Without it (the reference) a
    /// stale quote the market left behind is never picked off unless a print says so.
    pub book_fills: bool,
    /// Leave a resting order alone when the new decision repeats its side and price,
    /// instead of cancelling and replacing it every 15 s.
    pub keep_unchanged: bool,
    /// The trial ends after this many days; `None` runs until the drawdown stop.
    pub trial_days: Option<i64>,
    /// Fraction of peak equity the account may lose. Absent = fixed reference stop.
    pub drawdown_fraction: Option<f64>,
    pub seed: u64,
    /// The account may also be short one position: flat, it quotes both sides
    /// (`model::two_sided`). Off (the reference): flat or long only.
    #[serde(default)]
    pub shorts: bool,
}

impl Config {
    /// The reference replay: model policy, 1-s latency, pessimistic queue, post-only entries.
    pub fn reference() -> Self {
        Self { strategy: Strategy::Model(Policy::default()), variant: 0, latency: Latency::Fixed(1.0), queue: Queue::RiskAverse,
               post_only: true, post_only_exits: false, book_fills: false, keep_unchanged: false,
               trial_days: Some(7), drawdown_fraction: None, seed: 0, shorts: false }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Fill {
    pub time_ns: i64,
    pub buy: bool,
    pub quantity: f64,
    pub price: f64,
    pub fee: f64,
    pub maker: bool,
    /// Filled by a book that came through the order, not by a print (`Config::book_fills`).
    #[serde(default)]
    pub book: bool,
}

/// One round trip, flat to flat.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Cycle {
    pub entry_ns: i64,
    pub exit_ns: i64,
    pub pnl: f64,
    /// False when a capture gap overlapped it: its fills cannot be trusted.
    pub observable: bool,
}

/// Persistent risk latch. Absent equity never advances the high-water mark.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Trial {
    pub started_ns: Option<i64>,
    pub peak_equity: Option<f64>,
    pub equity: Option<f64>,
    pub stopped: Option<String>,
}

impl Trial {
    fn update(&mut self, equity: Option<f64>, now_ns: i64, eligible: bool, cfg: &Config) {
        let Some(equity) = equity.filter(|e| e.is_finite() && self.stopped.is_none()) else { return };
        let started = match self.started_ns {
            Some(started) => started,
            None if eligible => { self.peak_equity = Some(equity); *self.started_ns.insert(now_ns) }
            None => return,
        };
        let peak = self.peak_equity.unwrap_or(equity).max(equity);
        (self.peak_equity, self.equity) = (Some(peak), Some(equity));
        let limit = cfg.drawdown_fraction.map_or(TRIAL_DRAWDOWN, |fraction| peak * fraction);
        if equity <= peak - limit {
            self.stopped = Some("trial_drawdown".into());
        } else if cfg.trial_days.is_some_and(|days| now_ns - started >= days * DAY) {
            self.stopped = Some("trial_complete".into());
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
struct Order {
    id: u64,
    buy: bool,
    price: f64,
    remaining: f64,
    /// Accepted by the venue, and when.
    active: bool,
    #[serde(default)]
    since_ns: i64,
    /// Displayed size ahead of us; `None` while our price is beyond the captured depth.
    ahead: Option<f64>,
    /// A capture gap overlapped it.
    uncertain: bool,
    /// A quote, as opposed to a liquidation.
    passive: bool,
    /// Level size at the last book, and volume printed at our price since.
    level: f64,
    printed: f64,
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
enum Dynamic {
    Activate(u64),
    Cancel,
}

/// Side, price, quantity and whether it is a passive quote.
type Plan = (bool, f64, f64, bool);

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Account {
    pub cfg: Config,
    /// USDC since the start; base units held (negative: short).
    pub cash: f64,
    pub quantity: f64,
    pub fees: f64,
    pub funding_paid: f64,
    /// Orders sent and not yet filled or cancelled: one, or a bid and an ask while a
    /// two-sided account is flat.
    quotes: Vec<Order>,
    /// Our own pending events, in the order they were scheduled.
    pending: Vec<(i64, Dynamic)>,
    pending_cancel: bool,
    first_fill: Option<i64>,
    cycle_cash: f64,
    cycle_notional: f64,
    cooldown_ns: i64,
    closed_pending: bool,
    cycle_uncertain: bool,
    force_gap_exit: bool,
    pub trial: Trial,
    /// No new entries, and any position is closed: set from outside (e.g. no gamma today).
    #[serde(default)]
    pub paused: bool,
    rng: u64,
    /// Outputs, appended as they happen; the caller may drain them.
    pub fills: Vec<Fill>,
    pub cycles: Vec<Cycle>,
    pub errors: BTreeSet<String>,
    pub gap_events: u64,
    /// Latest wealth if liquidated into the received book, its peak and largest fall.
    pub liquidation_pnl: Option<f64>,
    peak_pnl: f64,
    pub max_drawdown: f64,
    pub placed: u64,
    pub cancelled: u64,
    /// Post-only orders the venue would have rejected.
    pub rejected: u64,
    /// Fills from a book that came through a resting order (see `Config::book_fills`).
    #[serde(default)]
    pub swept: u64,
    /// Decisions that could not be made on a current book and valid parameters, protective
    /// exits included: the visible depth cannot hold the position, or the forecast does not reach.
    #[serde(default)]
    pub undecided: u64,
}

fn event_ns(book: &Book) -> i64 {
    book.exchange_ms.unwrap_or(0) * 1_000_000
}

fn fresh(book: Option<&Book>, at: i64) -> Option<&Book> {
    book.filter(|b| at - event_ns(b) <= MAX_AGE)
}

/// Displayed same-side size at `price`; zero inside the captured depth with no level there;
/// `None` beyond the captured depth, where a missing level never implies an empty queue.
fn visible_queue(book: &Book, buy: bool, price: f64) -> Option<f64> {
    let side = if buy { &book.bids } else { &book.asks };
    if let Some(i) = (0..side.n).find(|i| (side.px[*i] - price).abs() < 1e-8) {
        return Some(side.sz[i]);
    }
    let last = side.px[side.n.checked_sub(1)?];
    (if buy { price >= last } else { price <= last }).then_some(0.0)
}

/// Re-estimate the queue ahead of one resting order from a new book.
fn requeue(order: &mut Order, queue: Queue, book: &Book) {
    let Some(size) = visible_queue(book, order.buy, order.price) else { return };
    order.ahead = Some(match (order.ahead, queue) {
        (None, Queue::FrontOfQueue) => 0.0,
        (None, _) => size,
        (Some(ahead), Queue::PowerProb(n)) => {
            // The level shrank by more than the prints explain: someone cancelled.
            let cancelled = order.level - size - order.printed;
            // Behind us at the last book; prints since then came off the front.
            let behind = (order.level - order.printed - ahead).max(0.0);
            let share = if ahead > 0.0 { ahead.powf(n) / (ahead.powf(n) + behind.powf(n)) } else { 0.0 };
            let ahead = if cancelled > 0.0 { ahead - share * cancelled + (behind - (1.0 - share) * cancelled).min(0.0) } else { ahead };
            ahead.max(0.0).min(size)
        }
        (Some(ahead), _) => ahead.min(size),
    });
    (order.level, order.printed) = (size, 0.0);
}

fn repeats(plans: &[Plan], quotes: &[Order]) -> bool {
    plans.len() == quotes.len() && plans.iter().all(|(buy, price, _, passive)| {
        *passive && quotes.iter().any(|order| order.passive && order.buy == *buy && (order.price - price).abs() < 1e-12)
    })
}

impl Account {
    pub fn new(cfg: Config) -> Self {
        Self { cfg, cash: 0.0, quantity: 0.0, fees: 0.0, funding_paid: 0.0, quotes: Vec::new(), pending: Vec::new(),
               pending_cancel: false, first_fill: None, cycle_cash: 0.0, cycle_notional: 0.0, cooldown_ns: 0, closed_pending: false,
               cycle_uncertain: false, force_gap_exit: false, trial: Trial::default(), paused: false, rng: cfg.seed, fills: Vec::new(),
               cycles: Vec::new(), errors: BTreeSet::new(), gap_events: 0, liquidation_pnl: None, peak_pnl: 0.0, max_drawdown: 0.0,
               placed: 0, cancelled: 0, rejected: 0, swept: 0, undecided: 0 }
    }

    fn params<'a>(&self, m: &'a Market) -> Option<&'a Params> {
        m.calib[self.cfg.variant].0.as_deref()
    }

    /// Standard normal draw (SplitMix64, Box–Muller).
    fn normal(&mut self) -> f64 {
        let mut uniform = || {
            self.rng = self.rng.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = self.rng;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            ((z ^ (z >> 31)) >> 11) as f64 / (1u64 << 53) as f64
        };
        let (u, v) = (1.0 - uniform(), uniform());
        (-2.0 * u.ln()).sqrt() * (std::f64::consts::TAU * v).cos()
    }

    fn latency(&mut self) -> i64 {
        (1e9 * match self.cfg.latency {
            Latency::Fixed(seconds) => seconds,
            Latency::LogNormal { median, sigma } => median * (sigma * self.normal()).exp(),
        }).round() as i64
    }

    /// A capture problem while exposed: the orders and the open cycle can no longer be trusted.
    /// As in the Python replay this marks whatever the account holds now, also an order still
    /// on its way and exposure that began after a late print happened. It can only label
    /// too many round trips unobservable and force too many exits, never too few.
    fn capture_gap(&mut self, reason: &str) {
        if self.quantity == 0.0 && self.quotes.is_empty() {
            return;
        }
        self.errors.insert(reason.into());
        self.gap_events += 1;
        for order in &mut self.quotes {
            order.uncertain = true;
        }
        if self.quantity != 0.0 {
            (self.cycle_uncertain, self.force_gap_exit) = (true, true);
        }
    }

    /// Wealth if the position were closed into `book` now. Flat cash needs no price.
    fn mark(&self, at: i64, book: Option<&Book>, m: &Market) -> Option<f64> {
        if self.quantity.abs() <= 1e-12 {
            return Some(self.cash);
        }
        let fee = self.params(m).map_or(0.00045, |p| p.market.taker_fee);
        Some(self.cash + close_out(fresh(book, at)?, self.quantity, fee).ok()?.0)
    }

    /// How much of `order` may fill now: all of it, except that an account without shorts
    /// never sells more than it holds.
    fn room(&self, order: &Order) -> f64 {
        if order.buy || self.cfg.shorts { order.remaining } else { order.remaining.min(self.quantity) }
    }

    fn observe(&mut self, value: f64) {
        self.liquidation_pnl = Some(value);
        self.peak_pnl = self.peak_pnl.max(value);
        self.max_drawdown = self.max_drawdown.max(self.peak_pnl - value);
    }

    fn fill(&mut self, at: i64, buy: bool, amount: f64, price: f64, taker: bool, uncertain: bool, m: &Market) {
        let Some(market) = self.params(m).map(|p| &p.market).filter(|_| amount > 1e-12) else { return };
        let signed = if buy { amount } else { -amount };
        // More than the position it meets: the fill closes that round trip, and the rest opens the next.
        if self.quantity * signed < 0.0 && amount > self.quantity.abs() + 1e-10 {
            let closing = self.quantity.abs();
            self.fill(at, buy, closing, price, taker, uncertain, m);
            return self.fill(at, buy, amount - closing, price, taker, uncertain, m);
        }
        if self.quantity.abs() <= 1e-12 {
            (self.first_fill, self.cycle_cash, self.cycle_notional) = (Some(at), self.cash, 0.0);
            (self.cycle_uncertain, self.force_gap_exit) = (uncertain, uncertain);
        }
        if self.quantity * signed >= 0.0 {
            self.cycle_notional += amount * price; // entry notional, the position stop's scale
        }
        let maker = !taker;
        let cost = amount * price * if maker { market.maker_fee } else { market.taker_fee };
        self.fees += cost;
        self.cash += if buy { -amount * price - cost } else { amount * price - cost };
        self.quantity += signed;
        self.fills.push(Fill { time_ns: at, buy, quantity: amount, price, fee: cost, maker, book: false });
        if self.quantity.abs() < 1e-10 {
            self.quantity = 0.0;
            self.cycles.push(Cycle { entry_ns: self.first_fill.unwrap_or(at), exit_ns: at, pnl: self.cash - self.cycle_cash,
                                     observable: !self.cycle_uncertain });
            (self.cycle_uncertain, self.force_gap_exit, self.first_fill, self.closed_pending) = (false, false, None, true);
        }
    }

    /// Take what the visible book offers at or inside the order's limit, as a taker.
    fn execute_marketable(&mut self, at: i64, id: u64, m: &Market) {
        let Some(book) = fresh(m.physical.as_ref(), at) else { return }; // unseen book: the order just rests
        let Some(index) = self.quotes.iter().position(|o| o.id == id) else { return };
        let mut order = self.quotes.remove(index);
        let side = if order.buy { &book.asks } else { &book.bids };
        for i in 0..side.n {
            if (order.buy && side.px[i] > order.price) || (!order.buy && side.px[i] < order.price) {
                break;
            }
            let amount = side.sz[i].min(self.room(&order));
            self.fill(at, order.buy, amount, side.px[i], true, order.uncertain, m);
            order.remaining -= amount;
            if order.remaining < 1e-10 {
                return;
            }
        }
        self.quotes.insert(index, order);
    }

    /// The other side now stands at or through our resting price: taken as hit (see
    /// `Config::book_fills`). It fills at its own price, as maker, up to the size that
    /// came through. A book older than the order (a late one) says nothing about it.
    fn sweep(&mut self, at: i64, book: &Book, m: &Market) {
        for mut order in std::mem::take(&mut self.quotes) {
            if order.active && order.since_ns <= event_ns(book) {
                let side = if order.buy { &book.asks } else { &book.bids };
                let through: f64 = (0..side.n).take_while(|i| if order.buy { side.px[*i] <= order.price } else { side.px[*i] >= order.price })
                    .map(|i| side.sz[i]).sum();
                let amount = through.min(self.room(&order));
                if amount > 1e-12 {
                    let before = self.fills.len();
                    self.fill(at, order.buy, amount, order.price, false, order.uncertain, m);
                    self.fills[before..].iter_mut().for_each(|fill| fill.book = true);
                    self.swept += 1;
                    order.remaining -= amount;
                }
            }
            if order.remaining >= 1e-10 {
                self.quotes.push(order);
            }
        }
    }

    /// Re-estimate the queue ahead of every resting order from a new book.
    fn update_queues(&mut self, book: &Book) {
        let queue = self.cfg.queue;
        // A book older than the order (a late one) says nothing about its queue.
        for order in self.quotes.iter_mut().filter(|o| o.active && o.since_ns <= event_ns(book)) {
            requeue(order, queue, book);
        }
    }

    /// What to send now with no order resting. Risk decisions see only received books.
    fn plan(&mut self, at: i64, m: &Market) -> Vec<Plan> {
        if self.closed_pending {
            let lock = SECOND * match self.cfg.strategy { Strategy::Model(policy) => policy.lock_seconds, Strategy::FixedQuote => 900 };
            (self.cooldown_ns, self.closed_pending) = ((at.div_euclid(lock) + 1) * lock, false);
        }
        let value = self.mark(at, m.received.as_ref(), m);
        let (params, accepted) = (self.params(m), m.calib[self.cfg.variant].1);
        let eligible = accepted && !self.paused && params.is_some_and(|p| validate(p, &m.pair, at, true).is_ok()) && at >= m.uncertain_until_ns;
        self.trial.update(value.map(|v| INITIAL_EQUITY + v), at, eligible, &self.cfg);
        if let Some(value) = value {
            self.observe(value);
        }
        let stopped = self.trial.stopped.is_some();
        let mut protective = stopped || !eligible || self.force_gap_exit;
        if let (true, Some(first)) = (self.quantity != 0.0, self.first_fill) {
            protective |= at - first >= HORIZON * SECOND;
            protective |= value.is_some_and(|v| v - self.cycle_cash <= -POSITION_STOP * self.cycle_notional);
        }
        if self.quantity == 0.0 && (!eligible || stopped || at < self.cooldown_ns) {
            return Vec::new();
        }
        let (Some(book), Some(params)) = (fresh(m.received.as_ref(), at), params) else { return Vec::new() };
        // Closing the position: sell a long, buy back a short.
        let (short, size) = (self.quantity < 0.0, self.quantity.abs());
        let close = move |price: f64| (short, price, size, false);
        if self.quantity != 0.0 && protective {
            let exit = close_out(book, self.quantity, params.market.taker_fee);
            self.undecided += u64::from(exit.is_err());
            return exit.map(|(_, price)| close(price)).into_iter().collect();
        }
        let remaining = self.first_fill.map_or(HORIZON as f64, |first| HORIZON as f64 - (at - first) as f64 / 1e9);
        let Ok(quotes) = (match self.cfg.strategy {
            Strategy::Model(policy) => decide(params, &policy, book, at, self.quantity, remaining, self.cfg.shorts),
            Strategy::FixedQuote => fixed_quote(params, book, self.quantity, remaining, self.cfg.shorts),
        }) else {
            self.undecided += 1;
            return Vec::new();
        };
        let quote = |buy: bool, price: Option<f64>| price.map(|price| (buy, price, quotes.quantity, true));
        [quote(true, quotes.bid), quote(false, quotes.ask), quotes.liquidate.map(close)].into_iter().flatten().collect()
    }

    fn decide(&mut self, at: i64, m: &Market) {
        let plans = self.plan(at, m);
        if plans.is_empty() {
            return;
        }
        // A bid and an ask leave in one request: one latency for both.
        let effective = at + self.latency();
        for (buy, price, remaining, passive) in plans {
            self.placed += 1;
            self.quotes.push(Order { id: self.placed, buy, price, remaining, active: false, since_ns: 0, ahead: None, uncertain: false,
                                     passive, level: 0.0, printed: 0.0 });
            self.pending.push((effective, Dynamic::Activate(self.placed)));
        }
    }

    /// The venue accepts the order: post-only check, then anything marketable, then the queue.
    fn activate(&mut self, at: i64, id: u64, m: &Market) {
        let (cfg, position) = (self.cfg, self.quantity);
        let Some(index) = self.quotes.iter().position(|o| o.id == id) else { return };
        let order = &mut self.quotes[index];
        (order.active, order.since_ns) = (true, at);
        let book = fresh(m.physical.as_ref(), at);
        let crosses = book.is_some_and(|b| if order.buy { b.asks.px[0] <= order.price } else { b.bids.px[0] >= order.price });
        // An entry opens a position; an exit quotes against the one held. Without shorts: buys and sells.
        let entry = if cfg.shorts { position == 0.0 || order.buy == (position > 0.0) } else { order.buy };
        if crosses && if entry { cfg.post_only } else { order.passive && cfg.post_only_exits } {
            self.quotes.remove(index); // rejected; the next loop decides again
            self.rejected += 1;
        }
        self.execute_marketable(at, id, m);
        match (book, self.quotes.iter_mut().find(|o| o.id == id)) {
            (Some(book), Some(order)) => requeue(order, cfg.queue, book),
            // Accepted unseen: whether a post-only order would have been rejected is unknown.
            (None, Some(_)) => self.capture_gap(BOOK_GAP),
            _ => {}
        }
    }

    /// Run our own events due strictly before `before_ns`. Call before every tape event.
    pub fn drain(&mut self, before_ns: i64, m: &Market) {
        while let Some(i) = (0..self.pending.len()).filter(|i| self.pending[*i].0 < before_ns).min_by_key(|i| self.pending[*i].0) {
            match self.pending.remove(i) {
                (at, Dynamic::Activate(id)) => self.activate(at, id, m),
                (at, Dynamic::Cancel) => {
                    self.quotes.clear();
                    self.pending_cancel = false;
                    self.decide(at, m);
                }
            }
        }
    }

    /// One tape event, seen before the market state absorbs it.
    pub fn handle(&mut self, event: &Event, m: &Market, tape: &Tape) {
        let at = event.at_ns;
        match event.kind {
            Kind::Book { index, gap } => {
                let book = &tape.books[index as usize];
                if gap {
                    self.capture_gap(BOOK_GAP);
                }
                if self.cfg.book_fills {
                    self.sweep(at, book, m);
                }
                self.update_queues(book);
            }
            Kind::UncertainClock { .. } => self.capture_gap("Rejected clock during order/inventory exposure"),
            Kind::Loop => {
                if fresh(m.physical.as_ref(), at).is_none() {
                    self.capture_gap(BOOK_GAP);
                }
                if self.pending_cancel {
                } else if self.quotes.is_empty() {
                    self.decide(at, m);
                } else if !(self.cfg.keep_unchanged && self.unchanged(at, m)) {
                    // The old orders stay exposed until the cancellation takes effect.
                    self.pending_cancel = true;
                    self.cancelled += 1;
                    let at = at + self.latency();
                    self.pending.push((at, Dynamic::Cancel));
                }
            }
            // A print we learn of late happened in the past. Books since then already show
            // what it took from the queue, and whether it reached us is unknown: it fills
            // nothing and makes the exposure uncertain.
            Kind::Trade { event_ns, .. } if event_ns < at => self.capture_gap("Late print during order/inventory exposure"),
            Kind::Trade { buy, px, sz, .. } => self.print(at, buy, px, sz, m),
            Kind::Funding { rate, mark } if self.quantity != 0.0 => {
                match mark.filter(|p| p.is_finite()).or_else(|| m.physical.as_ref().map(Book::mid)) {
                    Some(price) => {
                        let charge = self.quantity * price * rate;
                        self.cash -= charge;
                        self.funding_paid += charge;
                    }
                    None => { self.errors.insert("Funding mark unavailable".into()); }
                }
            }
            Kind::MissingFunding if self.quantity != 0.0 => self.capture_gap("Settled funding observation missing"),
            Kind::Terminal => {
                self.quotes.clear();
                if self.mark(at, m.physical.as_ref(), m).is_none() {
                    // No fresh book to close into: the position leaves at the first chance and
                    // its round trip, which now spans two evaluation blocks, is not counted as observed.
                    self.capture_gap("Terminal liquidation unobservable");
                    return;
                }
                if let (true, Some(book), Some(p)) = (self.quantity != 0.0, m.physical.as_ref(), self.params(m)) {
                    let (taker, short, size) = (p.market.taker_fee, self.quantity < 0.0, self.quantity.abs());
                    if let Ok((cash, _)) = close_out(book, self.quantity, taker) {
                        // One fill at the average price of the levels taken.
                        self.fill(at, short, size, cash.abs() / size / if short { 1.0 + taker } else { 1.0 - taker }, true, false, m);
                    }
                }
                self.observe(self.cash);
            }
            _ => {}
        }
    }

    /// The new decision repeats the resting quotes, side for side and price for price. An
    /// order to close at the book is never a repeat: it must be sent, also when a quote (or
    /// the rest of an earlier close) already rests at its limit price.
    /// Sizes are not compared: a kept order has the size the stake gave at its own price.
    /// Ceiling: when one quote of a two-sided pair changes, both are cancelled and the
    /// unchanged one rejoins the back of its queue. That understates the two-sided
    /// `keep_quote` cell under the queue models; to lift it, cancel by order id.
    fn unchanged(&mut self, at: i64, m: &Market) -> bool {
        let plans = self.plan(at, m);
        repeats(&plans, &self.quotes)
    }

    /// A public print against our resting orders. It can only meet the one on its other side.
    fn print(&mut self, at: i64, buy: bool, px: f64, sz: f64, m: &Market) {
        // At or through a resting order while the book is stale: the queue it met is unknown,
        // and a fill that closes the round trip here would otherwise close it as observed.
        let reaches = |o: &Order| o.active && buy != o.buy && if o.buy { px < o.price + 1e-8 } else { px > o.price - 1e-8 };
        if self.quotes.iter().any(reaches) && fresh(m.physical.as_ref(), at).is_none() {
            self.capture_gap(BOOK_GAP);
        }
        for mut order in std::mem::take(&mut self.quotes) {
            if !order.active || self.meet(at, buy, px, sz, &mut order, m) {
                self.quotes.push(order);
            }
        }
    }

    /// One print against one resting order; false once the order is filled.
    fn meet(&mut self, at: i64, buy: bool, px: f64, sz: f64, order: &mut Order, m: &Market) -> bool {
        let touched = buy != order.buy && (px - order.price).abs() < 1e-8;
        let crossed = buy != order.buy && if order.buy { px < order.price } else { px > order.price };
        let mut amount = sz;
        if touched {
            let Some(ahead) = order.ahead else { return true }; // no queue claim outside the observed depth
            let consumed = amount.min(ahead);
            order.ahead = Some(ahead - consumed);
            order.printed += sz;
            amount -= consumed;
        }
        if crossed {
            order.ahead = Some(0.0);
        }
        if (crossed || touched) && amount > 1e-12 {
            // Even a through-print fills no more than it printed: historical flow does not
            // include our order's demand for liquidity.
            let amount = amount.min(self.room(order));
            self.fill(at, order.buy, amount, order.price, false, order.uncertain, m);
            order.remaining -= amount;
        }
        order.remaining >= 1e-10
    }
}

/// Replay a tape through one market and its accounts. Accounts never interact, so each
/// group of them replays the tape on its own thread against its own copy of the market.
/// Ceiling: every account solves its own recursion at each 15-s decision (about 50 us) and
/// sees every event; a busy coin-day of 66 accounts costs about 100 CPU-seconds. Flat
/// accounts of one cell under different scenarios solve the same problem; if that gets
/// too slow, share those decisions per instant, keyed by policy, variant, quantity and
/// remaining time.
/// Returns the tape's decision instants and at how many of them the latest book received
/// was current, which is what a decision needs: the share of the span the market was observed.
pub fn run(market: &mut Market, accounts: &mut [Account], tape: &Tape) -> (u32, u32) {
    let (start, size) = (&*market, accounts.len().div_ceil(rayon::current_num_threads()).max(1));
    accounts.par_chunks_mut(size).for_each(|group| {
        let mut market = start.clone();
        for event in &tape.events {
            for account in group.iter_mut() {
                account.drain(event.at_ns, &market);
                account.handle(event, &market, tape);
            }
            market.apply(event, tape);
        }
    });
    let (mut instants, mut seen) = (0, 0);
    for event in &tape.events {
        if matches!(event.kind, Kind::Loop) {
            instants += 1;
            seen += u32::from(fresh(market.received.as_ref(), event.at_ns).is_some());
        }
        market.apply(event, tape);
    }
    (instants, seen)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn drawdown_follows_the_equity_peak_and_stays_stopped() {
        let mut trial = Trial::default();
        let cfg = Config { drawdown_fraction: Some(0.30), ..Config::reference() };
        for (time, equity) in [1000.0, 990.0, 1200.0, 840.01].into_iter().enumerate() {
            trial.update(Some(equity), time as i64 * SECOND, true, &cfg);
            assert_eq!(trial.stopped, None);
        }
        trial.update(Some(840.0), 4 * SECOND, true, &cfg);
        assert_eq!(trial.stopped.as_deref(), Some("trial_drawdown"));
        trial.update(Some(1250.0), 5 * SECOND, true, &cfg);
        assert_eq!(trial.peak_equity, Some(1200.0));
        assert_eq!(trial.stopped.as_deref(), Some("trial_drawdown"));

        let mut reference = Trial::default();
        reference.update(Some(1000.0), 0, true, &Config::reference());
        reference.update(Some(990.0), SECOND, true, &Config::reference());
        assert_eq!(reference.stopped.as_deref(), Some("trial_drawdown"));
    }

    /// Hyperliquid funding: position x oracle price x hourly rate, paid by longs when the
    /// rate is positive. 2 units at 100 USDC and +0.01 %/h cost 0.02 USDC.
    #[test]
    fn a_long_pays_positive_funding_on_the_oracle_price() {
        let (market, tape) = (Market::new("X/USDC:USDC", 1), Tape::default());
        let mut account = Account::new(Config::reference());
        let funding = |rate| Event { at_ns: 0, kind: Kind::Funding { rate, mark: Some(100.0) } };
        account.handle(&funding(1e-4), &market, &tape);
        assert_eq!((account.cash, account.funding_paid), (0.0, 0.0), "flat accounts pay nothing");
        account.quantity = 2.0;
        account.handle(&funding(1e-4), &market, &tape);
        assert!((account.cash + 0.02).abs() < 1e-15 && (account.funding_paid - 0.02).abs() < 1e-15);
        account.handle(&funding(-1e-4), &market, &tape);
        assert!(account.cash.abs() < 1e-15 && account.funding_paid.abs() < 1e-15, "a negative rate pays the long");
    }

    /// A resting bid at 99 behind 6 of a 10-unit level; the level then shows 5 with no print,
    /// so 5 were cancelled. Pessimistic: all behind us (still 5 ahead, the whole level).
    /// PowerProb(2): 36/(36+16) of them were ahead, leaving 6 - 0.6923 x 5 = 2.538.
    #[test]
    fn queue_models_split_a_cancellation_differently() {
        let side = |px: f64, sz: f64| crate::data::hub::Side { n: 1, px: [px, 0.0, 0.0, 0.0, 0.0], sz: [sz, 0.0, 0.0, 0.0, 0.0] };
        let book = Book { exchange_ms: Some(0), received_ns: 0, bids: side(99.0, 5.0), asks: side(101.0, 1.0) };
        let ahead = |queue: Queue, start: Option<f64>| {
            let mut order = Order { id: 1, buy: true, price: 99.0, remaining: 1.0, active: true, since_ns: 0, ahead: start, uncertain: false,
                                    passive: true, level: 10.0, printed: 0.0 };
            requeue(&mut order, queue, &book);
            order.ahead.unwrap()
        };
        assert_eq!(ahead(Queue::RiskAverse, Some(6.0)), 5.0);
        assert!((ahead(Queue::PowerProb(2.0), Some(6.0)) - (6.0 - 36.0 / 52.0 * 5.0)).abs() < 1e-12);
        assert_eq!(ahead(Queue::FrontOfQueue, Some(0.0)), 0.0);
        // After a print of 2 took 2 of the 6 ahead: 4 ahead, still 4 behind, and 10 - 5 - 2 = 3
        // cancelled, half of them ahead.
        let mut order = Order { id: 1, buy: true, price: 99.0, remaining: 1.0, active: true, since_ns: 0, ahead: Some(4.0), uncertain: false,
                                passive: true, level: 10.0, printed: 2.0 };
        requeue(&mut order, Queue::PowerProb(2.0), &book);
        assert!((order.ahead.unwrap() - 2.5).abs() < 1e-12, "{:?}", order.ahead);
        // Joining: behind the displayed size, except in the optimistic bound.
        assert_eq!((ahead(Queue::RiskAverse, None), ahead(Queue::PowerProb(2.0), None), ahead(Queue::FrontOfQueue, None)), (5.0, 5.0, 0.0));
    }

    fn resting(cfg: Config, buy: bool, price: f64, since_ns: i64) -> Account {
        let mut account = Account::new(cfg);
        account.quotes.push(Order { id: 1, buy, price, remaining: 1.0, active: true, since_ns, ahead: Some(5.0), uncertain: false,
                                    passive: true, level: 5.0, printed: 0.0 });
        account
    }

    /// A print received late happened in the past: it takes nothing from the queue (books
    /// since then already did) and makes the order uncertain. An on-time print counts.
    #[test]
    fn a_late_print_only_makes_the_exposure_uncertain() {
        let (market, tape) = (Market::new("X/USDC:USDC", 1), Tape::default());
        let print = |event_ns: i64| Event { at_ns: 20 * SECOND, kind: Kind::Trade { buy: false, px: 99.0, sz: 2.0, event_ns } };
        let mut late = resting(Config::reference(), true, 99.0, SECOND);
        late.handle(&print(5 * SECOND), &market, &tape);
        let order = late.quotes[0].clone();
        assert_eq!((order.ahead, order.printed, order.uncertain), (Some(5.0), 0.0, true));
        assert!(late.errors.contains("Late print during order/inventory exposure"));

        // On time and under a current book it counts; with no current book the queue it met is unknown.
        let side = |px: f64| crate::data::hub::Side { n: 1, px: [px, 0.0, 0.0, 0.0, 0.0], sz: [1.0, 0.0, 0.0, 0.0, 0.0] };
        let seen = Market { physical: Some(Book { exchange_ms: Some(19_000), received_ns: 19 * SECOND, bids: side(98.0), asks: side(100.0) }), ..market.clone() };
        let mut on_time = resting(Config::reference(), true, 99.0, SECOND);
        on_time.handle(&print(20 * SECOND), &seen, &tape);
        assert_eq!((on_time.quotes[0].ahead, on_time.quotes[0].uncertain, on_time.errors.len()), (Some(3.0), false, 0));
        let mut unseen = resting(Config::reference(), true, 99.0, SECOND);
        unseen.handle(&print(20 * SECOND), &market, &tape);
        assert!(unseen.quotes[0].uncertain && unseen.errors.contains(BOOK_GAP));
    }

    /// A kept quote must be the same quote; an order to close at the book is always sent.
    #[test]
    fn only_a_repeated_quote_is_kept() {
        let mut quotes = resting(Config::reference(), false, 101.0, 0).quotes;
        assert!(repeats(&[(false, 101.0, 1.0, true)], &quotes));
        assert!(!repeats(&[(false, 101.5, 1.0, true)], &quotes), "another price");
        assert!(!repeats(&[(true, 101.0, 1.0, true)], &quotes), "the other side");
        assert!(!repeats(&[(false, 101.0, 1.0, true), (true, 99.0, 1.0, true)], &quotes), "a second quote");
        assert!(!repeats(&[(false, 101.0, 1.0, false)], &quotes), "closing at the book, though a quote rests at that price");
        quotes[0].passive = false;
        assert!(!repeats(&[(false, 101.0, 1.0, true)], &quotes), "the rest of an earlier close is not a quote");
    }

    /// Asks at or below a resting bid mean the bid was hit, print or no print: 0.4 came
    /// through, so 0.4 of the order is gone. The reference (prints only) leaves it whole,
    /// and so does a book older than the order.
    #[test]
    fn a_book_through_a_resting_order_hits_it() {
        let side = |px: f64, sz: f64| crate::data::hub::Side { n: 1, px: [px, 0.0, 0.0, 0.0, 0.0], sz: [sz, 0.0, 0.0, 0.0, 0.0] };
        let book = |ms: i64, bid: f64, ask: f64| Book { exchange_ms: Some(ms), received_ns: ms * 1_000_000, bids: side(bid, 0.4), asks: side(ask, 0.4) };
        let tape = Tape { books: vec![book(10_000, 98.0, 98.9), book(10_000, 98.0, 99.5), book(5_000, 98.0, 98.9)], ..Tape::default() };
        let market = Market::new("X/USDC:USDC", 1);
        let after = |cfg: Config, index: u32| {
            let mut account = resting(cfg, true, 99.0, 8 * SECOND);
            account.handle(&Event { at_ns: 10 * SECOND, kind: Kind::Book { index, gap: false } }, &market, &tape);
            (account.quotes[0].remaining, account.swept)
        };
        let grid = Config { book_fills: true, ..Config::reference() };
        assert!((after(grid, 0).0 - 0.6).abs() < 1e-12 && after(grid, 0).1 == 1, "asks at 98.9 came through the bid at 99");
        assert_eq!(after(grid, 1), (1.0, 0), "asks above the bid leave it alone");
        assert_eq!(after(grid, 2), (1.0, 0), "a book from before the order existed");
        assert_eq!(after(Config::reference(), 0), (1.0, 0), "the reference fills from prints only");
    }
}
