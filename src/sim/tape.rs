//! The event tape one market replays: public observations and timers in one total order
//! (port of `backtest.prepare_replay_events`, gap-aware).
//!
//! Order: time, then prints before anything else at the same instant (a same-time snapshot
//! may already reflect a print), then insertion order. A book appears twice: when the venue
//! published it (fills and queues) and when we received it (decisions).
use std::sync::Arc;

use serde::{Deserialize, Serialize};

use crate::calib::grid::{clocks, trade_obs, MAX_AGE};
use crate::calib::params::{validate, Params, STEP};
use crate::data::hub::{Book, Ctx, Funding, Trade};
use crate::hl::rules::round_decimals;
use crate::time::{ceil_to, HOUR, MINUTE, SECOND};

/// A clock-rejected observation makes the next 15 s uncertain.
const UNCERTAIN: i64 = 15 * SECOND;

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Kind {
    /// Public print; `buy` is the aggressor side.
    Trade { buy: bool, px: f64, sz: f64 },
    UncertainClock { until_ns: i64 },
    /// The venue's book at its exchange time (index into `Tape::books`). `gap`: the book
    /// before it was already more than 2 s old, so the capture has a hole here.
    Book { index: u32, gap: bool },
    /// The same book at the time we could have seen it.
    ReceivedBook(u32),
    /// Index into each schedule of `Tape::schedules`.
    Params(u32),
    /// Hourly funding at `rate`; `mark` is the price it applies to (None: the book mid).
    Funding { rate: f64, mark: Option<f64> },
    MissingFunding,
    /// A 15-s decision.
    Loop,
    /// End of an evaluation block: cancel and liquidate.
    Terminal,
}

#[derive(Clone, Copy, Debug)]
pub struct Event {
    pub at_ns: i64,
    pub kind: Kind,
}

/// One parameter schedule per calibration variant; entry `i` of every schedule is
/// published by the same `Kind::Params(i)` event. `None` = that estimate failed.
pub type Schedule = Vec<Option<Arc<Params>>>;

#[derive(Default)]
pub struct Tape {
    pub books: Vec<Book>,
    pub schedules: Vec<Schedule>,
    pub events: Vec<Event>,
}

/// Where hourly funding comes from.
pub enum FundingSource<'a> {
    /// Settled rows from the archive (they arrive hours late), charged on the book mid:
    /// the Python reference, batch only, kept for parity tests.
    Settled(&'a [Funding]),
    /// The asset context received last before the hour: its predicted rate on its oracle
    /// price, which is how the venue charges. Available as the hour strikes.
    Context(&'a [Ctx]),
}

pub struct Span<'a> {
    pub start_ns: i64,
    pub end_ns: i64,
    /// Start flat on an empty tape: books from the 2 s before `start_ns` are replayed at it.
    pub seed: bool,
    /// Liquidate at `end_ns`.
    pub terminal: bool,
    pub funding: FundingSource<'a>,
    /// Exchange time of the book in force when the span starts, if any.
    pub previous_book_ns: Option<i64>,
    /// Judge book gaps on the Python reference's float-second clock, for parity tests.
    /// Two books exactly 2.000 s apart can then count as a gap, by rounding alone.
    pub reference_clock: bool,
}

/// Market state shared by every account of one coin.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct Market {
    pub pair: String,
    /// Latest book by exchange time, and latest book we had received.
    pub physical: Option<Book>,
    pub received: Option<Book>,
    pub uncertain_until_ns: i64,
    /// Per calibration variant: the last accepted parameters and whether the latest
    /// publication was accepted. Rejected updates keep the old fees for liquidation only.
    pub calib: Vec<(Option<Arc<Params>>, bool)>,
}

impl Market {
    pub fn new(pair: &str, variants: usize) -> Self {
        Self { pair: pair.into(), calib: vec![(None, false); variants], ..Self::default() }
    }

    pub fn apply(&mut self, event: &Event, tape: &Tape) {
        match event.kind {
            Kind::Book { index, .. } => self.physical = Some(tape.books[index as usize]),
            Kind::ReceivedBook(i) => self.received = Some(tape.books[i as usize]),
            Kind::UncertainClock { until_ns } => self.uncertain_until_ns = self.uncertain_until_ns.max(until_ns),
            Kind::Params(i) => for (calib, schedule) in self.calib.iter_mut().zip(&tape.schedules) {
                calib.1 = false;
                if let Some(p) = schedule[i as usize].as_ref().filter(|p| validate(p, &self.pair, event.at_ns, true).is_ok()) {
                    *calib = (Some(p.clone()), true);
                }
            },
            _ => {}
        }
    }
}

/// Build the tape of `[span.start_ns, span.end_ns]`. `books` and `trades` are archive rows
/// in any order and may extend beyond the span; `published_ns[i]` is when entry `i` of the
/// schedules becomes usable.
pub fn prepare(books: &[Book], trades: &[Trade], schedules: Vec<Schedule>, published_ns: &[i64], span: &Span) -> Tape {
    let (start, end) = (span.start_ns, span.end_ns);
    let mut tape = Tape { schedules, ..Tape::default() };
    let mut keyed: Vec<(i64, bool, Kind)> = Vec::new();
    let mut push = |at: i64, kind: Kind| if (start..=end).contains(&at) {
        keyed.push((at, !matches!(kind, Kind::Trade { .. }), kind));
    };

    let from = if span.seed { start - 2 * SECOND } else { start };
    let mut rows: Vec<(i64, i64, i64, bool, &Book)> = books.iter().filter_map(|book| {
        let (event, available, valid) = clocks(book.exchange_ms, book.received_ns);
        ((from..=end).contains(&event) && available <= end).then_some((event, book.received_ns, available, valid, book))
    }).collect();
    rows.sort_by_key(|row| (row.0, row.1));
    rows.dedup_by_key(|row| (row.0, row.1));
    for row in rows.iter().filter(|row| !row.3) {
        push(row.1, Kind::UncertainClock { until_ns: row.1 + UNCERTAIN });
    }
    for (event, _, available, _, book) in rows.into_iter().filter(|row| row.3) {
        let index = tape.books.len() as u32;
        tape.books.push(*book);
        push(event.max(start), Kind::Book { index, gap: false });
        push(available.max(start), Kind::ReceivedBook(index));
    }
    let prints = trade_obs(trades, start, end);
    for print in prints.iter().filter(|t| !t.clock_valid) {
        push(print.received_ns, Kind::UncertainClock { until_ns: print.received_ns + UNCERTAIN });
    }
    for print in prints.iter().filter(|t| t.clock_valid) {
        push(print.event_ns, Kind::Trade { buy: print.buy, px: print.px, sz: print.sz });
    }
    let mut order: Vec<usize> = (0..published_ns.len()).collect();
    order.sort_by_key(|i| published_ns[*i]);
    for i in order {
        push(published_ns[i].max(start), Kind::Params(i as u32));
    }
    let hours = (0..).map(|i| ceil_to(start, HOUR) + i * HOUR).take_while(|hour| *hour <= end);
    match &span.funding {
        FundingSource::Settled(rows) => {
            let mut settled: Vec<&Funding> = rows.iter()
                .filter(|f| (start..=end).contains(&(f.exchange_ms * 1_000_000)) && f.received_ns <= end).collect();
            settled.sort_by_key(|f| f.exchange_ms);
            settled.dedup_by_key(|f| f.exchange_ms);
            for f in &settled {
                push(f.exchange_ms * 1_000_000, Kind::Funding { rate: f.rate, mark: None });
            }
            // As the reference does it. Archived settlements are stamped a few ms past the
            // hour, so this exact-hour test reports every hour as missing.
            for hour in hours {
                if !settled.iter().any(|f| f.exchange_ms * 1_000_000 == hour) {
                    push(hour, Kind::MissingFunding);
                }
            }
        }
        // Ceiling: a linear scan per hour; contexts arrive about once a second.
        FundingSource::Context(rows) => for hour in hours {
            push(hour, rows.iter().filter(|c| (hour - 10 * MINUTE..hour).contains(&c.received_ns)).max_by_key(|c| c.received_ns)
                .and_then(|c| Some(Kind::Funding { rate: c.funding?, mark: Some(c.oracle?) })).unwrap_or(Kind::MissingFunding));
        },
    }
    for at in (0..).map(|i| start + i * STEP * SECOND).take_while(|at| *at < end) {
        push(at, Kind::Loop);
    }
    if span.terminal {
        push(end, Kind::Terminal);
    }
    keyed.sort_by_key(|(at, later, _)| (*at, *later)); // stable: insertion order breaks ties
    tape.events = keyed.into_iter().map(|(at_ns, _, kind)| Event { at_ns, kind }).collect();
    let seconds = |ns: i64| round_decimals(ns as f64 / 1e9, 6);
    let mut previous = span.previous_book_ns;
    for event in &mut tape.events {
        if let Kind::Book { index, gap } = &mut event.kind {
            *gap = previous.is_some_and(|before| if span.reference_clock {
                seconds(event.at_ns) - seconds(before) * 1000.0 / 1000.0 > 2.0
            } else {
                event.at_ns - before > MAX_AGE
            });
            previous = tape.books[*index as usize].exchange_ms.map(|ms| ms * 1_000_000);
        }
    }
    tape
}
