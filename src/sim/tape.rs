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
    /// Public print; `buy` is the aggressor side. `event_ns` is when it traded, which is
    /// before the event's own time when the print was received late.
    Trade { buy: bool, px: f64, sz: f64, event_ns: i64 },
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
    /// Books and prints that took effect at their receipt (see `LATE`): a capture-quality
    /// count, and the bound on what a different lateness rule could change.
    pub late: usize,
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
    /// Start on an empty market: books from the 2 s before `start_ns` are replayed at it.
    pub seed: bool,
    /// Liquidate at `end_ns`.
    pub terminal: bool,
    pub funding: FundingSource<'a>,
    /// Exchange time of the book in force when the span starts, if any.
    pub previous_book_ns: Option<i64>,
    /// The Python reference's conventions, for parity tests: the span is closed at its end,
    /// only rows available by then exist, nothing is ever late, and book gaps are judged
    /// on a float-second clock. Otherwise the span is half-open, so consecutive spans
    /// tile time, and the lateness rule below applies.
    pub reference: bool,
}

/// An observation received more than this after its exchange time takes effect at its
/// receipt instead. A follower that waits this long past a span's end has therefore seen
/// everything the span contains, and builds the same tape as a later batch run.
/// 30 s, because the wait costs nothing and a short one is not rare: on bad days 2-5 % of
/// prints arrive more than 2 s after they traded (the feed lags), but under 0.05 % more
/// than 30 s after. What is still late then is a reconnect, a real hole in the capture.
/// At 2 s a fifth of all round trips met a "late" print and were forced out.
pub const LATE: i64 = 30 * SECOND;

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
            // The newest by the venue's clock among those received: a snapshot that arrives
            // after a newer one does not take the decision back in time.
            Kind::ReceivedBook(i) => if self.received.is_none_or(|known| known.exchange_ms <= tape.books[i as usize].exchange_ms) {
                self.received = Some(tape.books[i as usize]);
            },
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

/// Build the tape of a span. `books` and `trades` are archive rows in any order and may
/// extend beyond the span; `published_ns[i]` is when entry `i` of the schedules becomes
/// usable. The tape of a long span equals the concatenated tapes of its pieces.
pub fn prepare(books: &[Book], trades: &[Trade], schedules: Vec<Schedule>, published_ns: &[i64], span: &Span) -> Tape {
    let (start, end, reference) = (span.start_ns, span.end_ns, span.reference);
    let mut tape = Tape { schedules, ..Tape::default() };
    let mut keyed: Vec<(i64, bool, Kind)> = Vec::new();
    let within = |at: i64| at >= start && (at < end || (reference && at == end));
    let effective = |event: i64, received: i64| if !reference && received - event > LATE { received } else { event };
    let mut push = |at: i64, kind: Kind| if within(at) || kind == Kind::Terminal {
        keyed.push((at, !matches!(kind, Kind::Trade { .. }), kind));
    };

    let from = if span.seed { start - 2 * SECOND } else { start };
    let mut rows: Vec<(i64, i64, i64, bool, &Book)> = books.iter().filter_map(|book| {
        let (event, available, valid) = clocks(book.exchange_ms, book.received_ns);
        (!reference || ((from..=end).contains(&event) && available <= end)).then_some((event, book.received_ns, available, valid, book))
    }).collect();
    rows.sort_by_key(|row| (row.0, row.1));
    rows.dedup_by_key(|row| (row.0, row.1));
    for row in rows.iter().filter(|row| !row.3) {
        push(row.1, Kind::UncertainClock { until_ns: row.1 + UNCERTAIN });
    }
    for (event, received, available, _, book) in rows.into_iter().filter(|row| row.3) {
        let (at, seen) = (effective(event, received), available);
        let (physical, visible) = (at >= from && within(at.max(start)), seen >= from && within(seen.max(start)));
        tape.late += usize::from(physical && at != event);
        if physical || visible {
            let index = tape.books.len() as u32;
            tape.books.push(*book);
            if physical {
                push(at.max(start), Kind::Book { index, gap: false });
            }
            if visible {
                push(seen.max(start), Kind::ReceivedBook(index));
            }
        }
    }
    let prints = if reference { trade_obs(trades, start, end) } else { trade_obs(trades, i64::MIN, i64::MAX) };
    for print in prints.iter().filter(|t| !t.clock_valid) {
        push(print.received_ns, Kind::UncertainClock { until_ns: print.received_ns + UNCERTAIN });
    }
    for print in prints.iter().filter(|t| t.clock_valid) {
        let at = effective(print.event_ns, print.received_ns);
        tape.late += usize::from(at != print.event_ns && within(at));
        push(at, Kind::Trade { buy: print.buy, px: print.px, sz: print.sz, event_ns: print.event_ns });
    }
    let mut order: Vec<usize> = (0..published_ns.len()).collect();
    order.sort_by_key(|i| published_ns[*i]);
    for i in order {
        push(if reference { published_ns[i].max(start) } else { published_ns[i] }, Kind::Params(i as u32));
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
    for at in (0..).map(|i| ceil_to(start, STEP * SECOND) + i * STEP * SECOND).take_while(|at| *at < end) {
        push(at, Kind::Loop);
    }
    if span.terminal {
        push(end, Kind::Terminal);
    }
    keyed.sort_by_key(|(at, later, _)| (*at, *later)); // stable: insertion order breaks ties
    tape.events = keyed.into_iter().map(|(at_ns, _, kind)| Event { at_ns, kind }).collect();
    let seconds = |ns: i64| round_decimals(ns as f64 / 1e9, 6);
    let (mut previous, books) = (span.previous_book_ns, &tape.books);
    tape.events.retain_mut(|event| {
        let Kind::Book { index, gap } = &mut event.kind else { return true };
        let exchange = books[*index as usize].exchange_ms.map(|ms| ms * 1_000_000);
        // A late book never replaces a newer one already in force.
        if !reference && previous.zip(exchange).is_some_and(|(before, now)| now < before) {
            return false;
        }
        *gap = previous.is_some_and(|before| if reference {
            seconds(event.at_ns) - seconds(before) * 1000.0 / 1000.0 > 2.0
        } else {
            event.at_ns - before > MAX_AGE
        });
        previous = exchange;
        true
    });
    tape
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::data::hub::Side;

    fn book(event_ms: i64, received_ns: i64) -> Book {
        let side = |px: f64| Side { n: 1, px: [px, 0.0, 0.0, 0.0, 0.0], sz: [1.0, 0.0, 0.0, 0.0, 0.0] };
        Book { exchange_ms: Some(event_ms), received_ns, bids: side(99.0), asks: side(101.0) }
    }

    /// A long span and its pieces give the same events: what lets a follower that advances
    /// minute by minute reproduce a batch backtest.
    #[test]
    fn tape_of_a_span_equals_its_pieces() {
        let ms = 1_000_000;
        // On time; received in the next piece; slow but within `LATE` (acts when it happened,
        // seen 25 s later, in the next piece); late (acts at receipt); stamped in the future.
        let books = [book(10_000, 10_100 * ms), book(99_900, 100_050 * ms), book(95_000, 120_000 * ms), book(101_000, 140_000 * ms),
                     book(150_000, 145_000 * ms), book(199_999, 200_001 * ms), book(100_500, 261_000 * ms)];
        let trade = |exchange_ms: i64, received_ms: i64, tid: u64| Trade { exchange_ms, received_ns: received_ms * ms, buy: true, px: 100.0, sz: 1.0, tid };
        let trades = [trade(99_950, 100_010, 1), trade(110_000, 135_000, 2), trade(60_000, 144_000, 3)];
        let span = |start: i64, end: i64, previous| Span { start_ns: start * SECOND, end_ns: end * SECOND, seed: false, terminal: false,
                                                           funding: FundingSource::Context(&[]), previous_book_ns: previous, reference: false };
        let events = |tape: &Tape| tape.events.iter().map(|e| (e.at_ns, match e.kind {
            Kind::Book { index, gap } => format!("book {:?} gap {gap}", tape.books[index as usize].exchange_ms),
            Kind::ReceivedBook(index) => format!("received {:?}", tape.books[index as usize].exchange_ms),
            other => format!("{other:?}"),
        })).collect::<Vec<_>>();
        let whole = events(&prepare(&books, &trades, vec![], &[], &span(0, 300, None)));
        let mut pieces = Vec::new();
        let mut previous = None;
        for (start, end) in [(0, 100), (100, 200), (200, 300)] {
            let tape = prepare(&books, &trades, vec![], &[], &span(start, end, previous));
            previous = tape.events.iter().rev().find_map(|e| match e.kind { Kind::Book { index, .. } => tape.books[index as usize].exchange_ms, _ => None })
                .map(|ms| ms * 1_000_000).or(previous);
            pieces.extend(events(&tape));
        }
        assert_eq!(whole, pieces);
        let at = |ms_time: i64, prefix: &str| whole.iter().any(|(at, kind)| *at == ms_time * ms && kind.starts_with(prefix));
        // The slow book is the venue's book when it happened and ours when it arrived; the slow print acts when it traded.
        assert!(at(95_000, "book Some(95000)") && at(120_000, "received Some(95000)") && at(110_000, "Trade"));
        // The late book acts when received; the late print too; the future-stamped book is rejected.
        assert!(whole.contains(&(140_000 * ms, "book Some(101000) gap true".into())));
        assert!(at(144_000, "Trade") && at(145_000, "UncertainClock"));
        assert!(!whole.iter().any(|(_, kind)| kind.contains("Some(150000)")));
        // A late book older than the one in force is seen (received) but never becomes the venue's book.
        assert!(whole.contains(&(261_000 * ms, "received Some(100500)".into())));
        assert!(!whole.iter().any(|(_, kind)| kind.starts_with("book Some(100500)")));
    }

    /// Funding as the venue charges it: the rate and oracle price of the last context
    /// received before the hour; an hour without one is reported, never guessed.
    #[test]
    fn hourly_funding_comes_from_the_last_context_before_the_hour() {
        let ctx = |received_ns: i64, funding: f64, oracle: f64| Ctx { received_ns, funding: Some(funding), mark: oracle, oracle: Some(oracle) };
        let contexts = [ctx(HOUR - 30 * SECOND, 1e-5, 99.0), ctx(HOUR - SECOND, 2e-5, 100.0), ctx(HOUR, 9e-5, 101.0)];
        let span = Span { start_ns: 0, end_ns: 3 * HOUR, seed: false, terminal: false, funding: FundingSource::Context(&contexts),
                          previous_book_ns: None, reference: false };
        let funding: Vec<(i64, Kind)> = prepare(&[], &[], vec![], &[], &span).events.iter()
            .filter(|e| matches!(e.kind, Kind::Funding { .. } | Kind::MissingFunding)).map(|e| (e.at_ns, e.kind)).collect();
        assert_eq!(funding, [(0, Kind::MissingFunding), (HOUR, Kind::Funding { rate: 2e-5, mark: Some(100.0) }), (2 * HOUR, Kind::MissingFunding)]);
    }
}
