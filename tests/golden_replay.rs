//! The Rust paper exchange reproduces the Python reference replay (`backtest.replay`,
//! gap-aware) fill by fill on hub data, fed the parameter schedule Python replayed.
//! Cells: the markout-aware default (mostly abstains), the model without the markout term
//! at 1 s and 10 s, a GTC control, the fixed quote, and a longer-horizon cell.
//! Needs the hub archive at `$AVMM_HUB`.
use std::sync::Arc;

use avmm::calib::params::Params;
use avmm::data::hub::{Book, Ctx, Funding, Hub, Side, Trade};
use avmm::model::quote::Policy;
use avmm::sim::account::{run, Account, Config, Latency, Queue, Strategy};
use avmm::sim::tape::{prepare, Event, FundingSource, Kind, Market, Span, Tape, LATE};
use avmm::time::{parse_iso, SECOND};
use serde::Deserialize;
use serde_json::{json, Value};

#[derive(Deserialize)]
struct FillFx {
    time: f64,
    side: String,
    quantity: f64,
    price: f64,
    fee: f64,
    liquidity: String,
}

#[derive(Deserialize)]
struct CycleFx {
    entry_time: f64,
    exit_time: f64,
    pnl: f64,
    observable: bool,
}

#[derive(Deserialize)]
struct ResultFx {
    fills: Vec<FillFx>,
    cycles: Vec<CycleFx>,
    net_pnl: Option<f64>,
    fees: f64,
    funding_paid: f64,
    round_trips: usize,
    errors: Vec<String>,
    max_drawdown: f64,
}

#[derive(Deserialize)]
struct CellFx {
    name: String,
    latency: f64,
    post_only: bool,
    result: ResultFx,
}

#[derive(Deserialize)]
struct Fixture {
    coin: String,
    start: String,
    end: String,
    published: Vec<String>,
    schedule: Vec<Value>,
    cells: Vec<CellFx>,
}

/// The fixture drops the variance curve (a cumulative sum of one number) to stay small.
fn params(mut value: Value) -> Option<Arc<Params>> {
    if value.is_null() {
        return None;
    }
    let variance = value["volatility"]["diagnostics"]["ewma_variance_per_sample"].as_f64().unwrap();
    let mut curve = vec![0.0];
    for i in 0..720 {
        curve.push(curve[i] + variance);
    }
    value["volatility"]["cumulative_log_variance"] = json!(curve);
    Some(Arc::new(serde_json::from_value(value).unwrap()))
}

fn close(got: f64, want: f64, tolerance: f64, what: &str) {
    assert!((got - want).abs() <= tolerance * want.abs().max(1.0), "{what}: got {got}, want {want}");
}

struct Data {
    fx: Fixture,
    start: i64,
    end: i64,
    books: Vec<Book>,
    trades: Vec<Trade>,
    funding: Vec<Funding>,
    contexts: Vec<Ctx>,
    schedule: Vec<Option<Arc<Params>>>,
    published: Vec<i64>,
}

fn load(coin: &str) -> Data {
    let text = std::fs::read_to_string(format!("golden/fixtures/replay_{coin}.json")).expect("run golden/gen_replay.py");
    let fx: Fixture = serde_json::from_str(&text).unwrap();
    let hub = Hub::new(vec![std::env::var("AVMM_HUB").expect("AVMM_HUB: path of the hub archive").into()]);
    let (start, end) = (parse_iso(&fx.start).unwrap(), parse_iso(&fx.end).unwrap());
    let (start_ms, end_ms) = (start / 1_000_000, end / 1_000_000);
    Data { start, end, books: hub.books(&fx.coin, (start - 2 * SECOND) / 1_000_000, end_ms).unwrap(),
           trades: hub.trades(&fx.coin, start_ms, end_ms).unwrap(), funding: hub.funding(&fx.coin, start_ms, end_ms).unwrap(),
           contexts: hub.contexts(&fx.coin, start_ms - 3_600_000, end_ms).unwrap(),
           schedule: fx.schedule.iter().cloned().map(params).collect(),
           published: fx.published.iter().map(|t| parse_iso(t).unwrap()).collect(), fx }
}

impl Data {
    /// `reference`: the Python conventions with settled funding; otherwise the grid's.
    fn tape(&self, reference: bool, context_funding: bool) -> Tape {
        let funding = if context_funding { FundingSource::Context(&self.contexts) } else { FundingSource::Settled(&self.funding) };
        let span = Span { start_ns: self.start, end_ns: self.end, seed: true, terminal: true, funding, previous_book_ns: None, reference };
        prepare(&self.books, &self.trades, vec![self.schedule.clone()], &self.published, &span)
    }

    fn replay(&self, tape: &Tape, cfg: Config) -> Account {
        let (mut market, mut accounts) = (Market::new(&format!("{}/USDC:USDC", self.fx.coin), 1), vec![Account::new(cfg)]);
        run(&mut market, &mut accounts, tape);
        accounts.remove(0)
    }
}

fn check(coin: &str) -> usize {
    let data = load(coin);
    let tape = data.tape(true, false);
    let mut total = 0;
    for cell in &data.fx.cells {
        let base = Policy::default();
        let strategy = match cell.name.as_str() {
            "default" => Strategy::Model(base),
            "no_markout" | "control" => Strategy::Model(Policy { markout: false, ..base }),
            "g10_h60" => Strategy::Model(Policy { markout: false, gamma_usdc: 10.0, planning_seconds: 3600, ..base }),
            "fixed" => Strategy::FixedQuote,
            other => panic!("unknown cell {other}"),
        };
        let cfg = Config { strategy, latency: Latency::Fixed(cell.latency), post_only: cell.post_only, ..Config::reference() };
        let started = std::time::Instant::now();
        let got = &data.replay(&tape, cfg);
        let (want, label) = (&cell.result, format!("{coin} {} {}s", cell.name, cell.latency));
        println!("{label}: {} fills, {} round trips, net {:?}, errors {:?}, {:.0?}", got.fills.len(), got.cycles.len(), want.net_pnl, got.errors, started.elapsed());
        assert_eq!(got.fills.len(), want.fills.len(), "{label}: fills");
        for (i, (g, w)) in got.fills.iter().zip(&want.fills).enumerate() {
            let what = format!("{label} fill {i}");
            assert!((g.time_ns as f64 / 1e9 - w.time).abs() < 1e-6, "{what}: time {} vs {}", g.time_ns, w.time);
            assert_eq!((g.buy, g.maker), (w.side == "buy", w.liquidity == "maker"), "{what}");
            close(g.quantity, w.quantity, 1e-12, &what);
            close(g.price, w.price, 1e-12, &what);
            close(g.fee, w.fee, 1e-12, &what);
        }
        assert_eq!((got.cycles.len(), want.cycles.len()), (want.round_trips, want.round_trips), "{label}: round trips");
        for (g, w) in got.cycles.iter().zip(&want.cycles) {
            assert!((g.entry_ns as f64 / 1e9 - w.entry_time).abs() < 1e-6 && (g.exit_ns as f64 / 1e9 - w.exit_time).abs() < 1e-6, "{label}");
            assert_eq!(g.observable, w.observable, "{label}");
            close(g.pnl, w.pnl, 1e-9, &label);
        }
        assert_eq!(got.errors.iter().cloned().collect::<Vec<_>>(), want.errors, "{label}: errors");
        assert_eq!(got.quantity == 0.0, want.net_pnl.is_some(), "{label}: flat at the end");
        if let Some(net) = want.net_pnl {
            close(got.cash, net, 1e-9, &label);
        }
        close(got.fees, want.fees, 1e-9, &label);
        close(got.funding_paid, want.funding_paid, 1e-9, &label);
        close(got.max_drawdown, want.max_drawdown, 1e-9, &label);
        total += got.fills.len();
    }
    total
}

#[test]
fn ledgers_match_python() {
    let fills = check("MNT") + check("PAXG");
    println!("{fills} fills match");
    assert!(fills >= 100, "parity over nearly empty ledgers proves little: {fills} fills");
}

/// Cash is the signed notional of the fills less fees and funding. A long is never worth
/// more than the stake at its fills; an account without shorts is never short. A short is
/// one position too, but the position is sized at the bid and sold above it, and bought
/// back up to the 1 % stop higher: within 3 % of the stake.
fn ledger_closes(account: &Account, label: &str) {
    let (mut cash, mut quantity) = (-account.funding_paid, 0.0f64);
    for fill in &account.fills {
        cash += if fill.buy { -1.0 } else { 1.0 } * fill.quantity * fill.price - fill.fee;
        quantity += if fill.buy { fill.quantity } else { -fill.quantity };
        assert!(quantity > -1e-9 || account.cfg.shorts, "{label}: short {quantity}");
        assert!(quantity * fill.price <= 50.0 + 1e-9 && -quantity * fill.price <= 51.5, "{label}: holds more than the stake ({quantity} at {})", fill.price);
    }
    close(account.cash, cash, 1e-9, label);
    close(account.fees, account.fills.iter().map(|f| f.fee).sum(), 1e-9, label);
}

/// The grid's tape conventions (half-open spans, late rows at receipt) on the day whose
/// reference ledger matches Python: what differs must come from late rows.
#[test]
fn grid_tape_reproduces_the_reference_ledger() {
    let data = load("MNT");
    let (reference, grid) = (data.tape(true, false), data.tape(false, false));
    let mut newest = i64::MIN;
    let mut ordered = data.books.clone();
    ordered.sort_by_key(|b| b.received_ns);
    let inversions = ordered.iter().filter(|b| { let old = b.exchange_ms.unwrap_or(0) < newest; newest = newest.max(b.exchange_ms.unwrap_or(0)); old }).count();
    println!("MNT: {} events ({} in the reference), {} late rows, {} books received after a newer one", grid.events.len(), reference.events.len(), grid.late, inversions);
    let no_markout = Strategy::Model(Policy { markout: false, ..Policy::default() });
    for (name, strategy) in [("no_markout", no_markout), ("fixed", Strategy::FixedQuote)] {
        let cfg = Config { strategy, ..Config::reference() };
        let (want, got) = (data.replay(&reference, cfg), data.replay(&grid, cfg));
        let same = want.fills.iter().zip(&got.fills).filter(|(a, b)| a == b).count();
        println!("{name}: {} fills, reference {}, {} identical in order; cash {:.6} vs {:.6}", got.fills.len(), want.fills.len(), same, got.cash, want.cash);
        ledger_closes(&got, name);
        assert_eq!(got.fills.len(), want.fills.len(), "{name}");
        // Late rows (received more than `LATE` after the venue's time), books and prints.
        let late: Vec<i64> = data.books.iter().map(|b| (b.exchange_ms.unwrap_or(0) * 1_000_000, b.received_ns))
            .chain(data.trades.iter().map(|t| (t.exchange_ms * 1_000_000, t.received_ns)))
            .filter(|(event, received)| received - event > LATE).map(|(_, received)| received).collect();
        for (a, b) in want.fills.iter().zip(&got.fills).filter(|(a, b)| a != b) {
            let near = late.iter().filter(|at| (*at - b.time_ns).abs() < 60 * SECOND).count();
            println!("  differs: reference {a:?}
           grid      {b:?}
           {near} late rows within a minute");
            assert!(near > 0, "{name}: a difference with no late row nearby");
        }
    }
}

/// Each execution flag moves the ledger in the direction its definition implies.
#[test]
fn execution_flags_move_fills_the_expected_way() {
    let data = load("MNT");
    let tape = data.tape(false, true);
    let base = Config { strategy: Strategy::Model(Policy { markout: false, ..Policy::default() }), trial_days: None, ..Config::reference() };
    let replay = |data: &Data, tape: &Tape, name: &str, cfg: Config| {
        let account = data.replay(tape, cfg);
        let maker = account.fills.iter().filter(|f| f.maker).count();
        println!("{} {name:22} fills {:3} maker {maker:3} swept {:3} trips {:3} net {:+.4} funding {:+.6} placed {} cancelled {} rejected {} errors {:?}", data.fx.coin,
                 account.fills.len(), account.swept, account.cycles.len(), account.cash, account.funding_paid, account.placed, account.cancelled, account.rejected, account.errors);
        ledger_closes(&account, name);
        (account, maker)
    };
    // PAXG trades at a one-tick spread behind long queues: the market where the queue model matters.
    let paxg = load("PAXG");
    let paxg_tape = paxg.tape(false, true);
    for (data, tape) in [(&data, &tape), (&paxg, &paxg_tape)] {
        let (_, pessimistic) = replay(data, tape, "risk-averse 1s", base);
        let (_, central) = replay(data, tape, "power-prob(2)", Config { queue: Queue::PowerProb(2.0), ..base });
        let (_, optimistic) = replay(data, tape, "front of queue", Config { queue: Queue::FrontOfQueue, ..base });
        assert!(pessimistic <= central && central <= optimistic, "maker fills are ordered by queue model: {pessimistic} {central} {optimistic}");
        assert!(pessimistic < optimistic, "the queue model must matter on a day with fills");
        // Quotes that came through a resting order without a print: how often, what they
        // cost, and how many a taker's print would have filled anyway within the quote's
        // life (15 s and a cancel). The rest rest on the assumption alone.
        let (swept, _) = replay(data, tape, "book fills", Config { book_fills: true, ..base });
        let book: Vec<_> = swept.fills.iter().filter(|f| f.book).collect();
        let printed = book.iter().filter(|f| data.trades.iter().any(|t| {
            let at = t.exchange_ms * 1_000_000;
            at >= f.time_ns && at <= f.time_ns + 17 * SECOND && t.buy != f.buy && if f.buy { t.px <= f.price + 1e-12 } else { t.px >= f.price - 1e-12 }
        })).count();
        println!("{} book fills: {} of {} fills; {printed} followed within 17 s by a print at or through their price", data.fx.coin, book.len(), swept.fills.len());
        assert!(!book.is_empty() && book.iter().all(|f| f.maker) && book.len() as u64 == swept.swept, "book fills are maker fills, and counted");
    }
    let run = |name: &str, cfg: Config| replay(&data, &tape, name, cfg);
    let (reference, _) = run("risk-averse 1s", base);

    let (same, _) = run("lognormal sigma 0", Config { latency: Latency::LogNormal { median: 1.0, sigma: 0.0 }, ..base });
    assert_eq!(same.fills, reference.fills, "a lognormal latency without spread is the fixed latency");
    let (jittered, _) = run("lognormal 0.95 s", Config { latency: Latency::LogNormal { median: 0.95, sigma: 0.25 }, seed: 7, ..base });
    let (again, _) = run("lognormal 0.95 s again", Config { latency: Latency::LogNormal { median: 0.95, sigma: 0.25 }, seed: 7, ..base });
    assert_eq!(jittered.fills, again.fills, "seeded latency draws repeat");

    let (exits, _) = run("post-only exits", Config { post_only_exits: true, ..base });
    assert!(exits.rejected >= reference.rejected);
    let (kept, _) = run("keep unchanged quotes", Config { keep_unchanged: true, ..base });
    assert!(kept.cancelled < reference.cancelled && kept.placed < reference.placed, "kept quotes are not cancelled and replaced");

    // The context's predicted rate just before the hour against what the venue then settled.
    let mut worst: f64 = 0.0;
    for settled in &data.funding {
        let hour = settled.exchange_ms / 3_600_000 * 3_600_000 * 1_000_000;
        let context = data.contexts.iter().filter(|c| c.received_ns < hour).max_by_key(|c| c.received_ns).unwrap();
        worst = worst.max((context.funding.unwrap() - settled.rate).abs());
    }
    println!("{} settled hours: largest |context rate - settled rate| = {worst:.3e} per hour", data.funding.len());
}

/// The day seen from the other side: prices reflected about `centre`; bids and asks,
/// buyers and sellers, the two intensity models and the sign of funding swapped. Both
/// versions have no fees and a fixed quote at a constant `distance`, which makes the
/// reflection exact (a fee or a distance in proportion to the price would not reflect).
fn symmetric(data: &Data, centre: f64, distance: f64, size: f64, mirror: bool) -> Tape {
    let reflect = |side: &Side| {
        let mut other = *side;
        other.px.iter_mut().take(side.n).for_each(|px| *px = 2.0 * centre - *px);
        other
    };
    let books: Vec<Book> = data.books.iter().map(|b| if mirror { Book { bids: reflect(&b.asks), asks: reflect(&b.bids), ..*b } } else { *b }).collect();
    let trades: Vec<Trade> = data.trades.iter().map(|t| if mirror { Trade { buy: !t.buy, px: 2.0 * centre - t.px, ..*t } } else { *t }).collect();
    let contexts: Vec<Ctx> = data.contexts.iter().map(|c| if mirror { Ctx { funding: c.funding.map(|rate| -rate), ..*c } } else { *c }).collect();
    let schedule = data.schedule.iter().map(|p| p.as_deref().map(|p| {
        let mut p = p.clone();
        (p.market.maker_fee, p.market.taker_fee, p.quantity) = (0.0, 0.0, size);
        for model in [&mut p.intensity.bid, &mut p.intensity.ask] {
            (model.min_delta, model.max_delta, model.quantity) = (distance, 2.0 * distance, size);
            (model.markout.delta, model.markout.value) = (vec![0.0, 2.0 * distance], vec![0.0, 0.0]);
        }
        if mirror {
            std::mem::swap(&mut p.intensity.bid, &mut p.intensity.ask);
            p.funding_rate = -p.funding_rate;
        }
        Arc::new(p)
    })).collect();
    let span = Span { start_ns: data.start, end_ns: data.end, seed: true, terminal: true, funding: FundingSource::Context(&contexts), previous_book_ns: None, reference: false };
    prepare(&books, &trades, vec![schedule], &data.published, &span)
}

/// What a two-sided account does long on a day it does short on the reflected day: every
/// fill at the same instant, on the other side, at the reflected price; the same round
/// trips, funding, gaps and final cash. The size is several positions so that partial
/// fills, and fills that cross from one side to the other, occur. (The 1 % position stop
/// is a share of the price, so it need not reflect, and no position is open at midnight:
/// the next test covers both.)
#[test]
fn a_mirrored_market_gives_the_mirrored_ledger() {
    let data = load("MNT");
    let centre = data.books[0].mid();
    let (distance, size) = (0.0006 * centre, 6.0 * data.schedule.iter().flatten().next().unwrap().quantity);
    let (tape, mirror) = (symmetric(&data, centre, distance, size, false), symmetric(&data, centre, distance, size, true));
    for book_fills in [false, true] {
        let cfg = Config { strategy: Strategy::FixedQuote, shorts: true, book_fills, post_only_exits: true, trial_days: None, ..Config::reference() };
        let (a, b) = (data.replay(&tape, cfg), data.replay(&mirror, cfg));
        assert_eq!(a.fills.len(), b.fills.len(), "fills");
        for (i, (x, y)) in a.fills.iter().zip(&b.fills).enumerate() {
            assert!(x.time_ns == y.time_ns && x.buy != y.buy && x.maker == y.maker && x.book == y.book
                    && (x.quantity - y.quantity).abs() < 1e-9 && (x.price + y.price - 2.0 * centre).abs() < 1e-9, "fill {i}: {x:?} vs {y:?}");
        }
        assert_eq!(a.cycles.len(), b.cycles.len(), "round trips");
        for (i, (x, y)) in a.cycles.iter().zip(&b.cycles).enumerate() {
            assert!(x.entry_ns == y.entry_ns && x.exit_ns == y.exit_ns && x.observable == y.observable && (x.pnl - y.pnl).abs() < 1e-7, "trip {i}: {x:?} vs {y:?}");
        }
        assert!((a.cash - b.cash).abs() < 1e-6 && (a.funding_paid - b.funding_paid).abs() < 1e-9, "cash {} vs {}, funding {} vs {}", a.cash, b.cash, a.funding_paid, b.funding_paid);
        assert_eq!((&a.errors, a.gap_events, a.swept, a.placed, a.cancelled, a.rejected), (&b.errors, b.gap_events, b.swept, b.placed, b.cancelled, b.rejected));

        // What the day exercised, counted on the original.
        let (mut position, mut longs, mut shorts, mut crossings, mut passive_exits, mut taker_exits, mut worst) = (0.0f64, 0, 0, 0, 0, 0, 0.0f64);
        for (i, fill) in a.fills.iter().enumerate() {
            let signed = if fill.buy { fill.quantity } else { -fill.quantity };
            if position == 0.0 {
                *(if fill.buy { &mut longs } else { &mut shorts }) += 1;
                // The closing part of a fill larger than the position precedes it, at the same instant.
                crossings += usize::from(i > 0 && a.fills[i - 1].time_ns == fill.time_ns && a.fills[i - 1].buy == fill.buy);
            } else if position * signed < 0.0 {
                *(if fill.maker { &mut passive_exits } else { &mut taker_exits }) += 1;
            }
            position += signed;
            position = if position.abs() < 1e-9 { 0.0 } else { position };
            worst = worst.max(position.abs());
        }
        let held = |low: i64, high: i64| a.cycles.iter().filter(|c| (low..high).contains(&((c.exit_ns - c.entry_ns) / SECOND))).count();
        let stopped = a.cycles.iter().filter(|c| c.pnl < -0.009 * size * centre).count();
        println!("book fills {book_fills}: {} fills ({} from books), {} trips; opened long {longs}, short {shorts}; {crossings} fills crossed zero; \
                  exits: {passive_exits} passive, {taker_exits} taker; trips held to the 30-min limit {}, lost over 0.9 % {stopped}, unobservable {}; \
                  ends at midnight {}; funding {:+.6}; largest position {:.2} of {size}; net {:+.4}",
                 a.fills.len(), a.fills.iter().filter(|f| f.book).count(), a.cycles.len(), held(1800, i64::MAX), a.cycles.iter().filter(|c| !c.observable).count(),
                 a.fills.iter().filter(|f| f.time_ns == data.end).count(), a.funding_paid, worst, a.cash);
        assert!(worst <= size + 1e-9, "more than one position: {worst}");
        assert!(longs >= 20 && shorts >= 20 && crossings >= 1 && passive_exits >= 20 && taker_exits >= 5 && a.funding_paid != 0.0,
                "the day did not exercise both sides");
        assert!(!book_fills || a.fills.iter().any(|f| f.book));
    }
}

/// The two forced exits, for a short and for the long that mirrors it, by hand. A print
/// through the quote opens the position. Then either the market moves 2 % against it and
/// the next decision (15-s loop, 1-s latency) closes it at the touch as a taker: the 1 %
/// position stop. Or midnight comes, and it is closed at the touch at once.
#[test]
fn a_short_is_forced_out_as_a_long_is() {
    let data = load("MNT");
    let (k, p) = data.schedule.iter().enumerate().find_map(|(k, p)| p.clone().map(|p| (k, p))).unwrap();
    let (t0, c, q) = (data.published[k] + 30 * SECOND, p.reference_mid, p.quantity);
    let delta = p.intensity.ask.min_delta.max(p.intensity.bid.min_delta).max(0.0005 * c);
    let side = |px: f64| Side { n: 1, px: [px, 0.0, 0.0, 0.0, 0.0], sz: [1e9, 0.0, 0.0, 0.0, 0.0] };
    for (short, stop) in [(true, true), (false, true), (true, false), (false, false)] {
        let against = if !stop { 1.0 } else if short { 1.02 } else { 0.98 };
        // A book a second: the market at `c`, then (stop) 2 % against the position from the third second on.
        let books: Vec<Book> = (0..20).map(|second| {
            let mid = if second < 3 { c } else { against * c };
            Book { exchange_ms: Some(t0 / 1_000_000 + second * 1000), received_ns: t0 + second * SECOND, bids: side(mid - 0.0005 * c), asks: side(mid + 0.0005 * c) }
        }).collect();
        let mut events = Vec::new();
        for second in 0..20 {
            let at_ns = t0 + second * SECOND;
            events.extend([Kind::Book { index: second as u32, gap: false }, Kind::ReceivedBook(second as u32)].map(|kind| Event { at_ns, kind }));
            if second % 15 == 0 {
                events.push(Event { at_ns, kind: Kind::Loop });
            }
            if second == 2 {
                // A taker through the quote on the side that opens the position.
                events.push(Event { at_ns: at_ns + SECOND / 2, kind: Kind::Trade { buy: short, px: if short { c + 3.0 * delta } else { c - 3.0 * delta }, sz: 10.0 * q, event_ns: at_ns + SECOND / 2 } });
            }
            if second == 5 && !stop {
                events.push(Event { at_ns, kind: Kind::Terminal });
            }
        }
        let tape = Tape { books, ..Tape::default() };
        let mut market = Market::new(&p.pair, 1);
        market.calib[0] = (Some(p.clone()), true);
        let mut account = Account::new(Config { strategy: Strategy::FixedQuote, shorts: true, trial_days: None, ..Config::reference() });
        for event in &events {
            account.drain(event.at_ns, &market);
            account.handle(event, &market, &tape);
            market.apply(event, &tape);
        }
        let (entry, exit) = (if short { c + delta } else { c - delta }, against * c + if short { 0.0005 * c } else { -0.0005 * c });
        let (maker, taker) = (p.market.maker_fee, p.market.taker_fee);
        let want = if short { q * entry * (1.0 - maker) - q * exit * (1.0 + taker) } else { q * exit * (1.0 - taker) - q * entry * (1.0 + maker) };
        let label = format!("{} {}", if short { "short" } else { "long" }, if stop { "stopped" } else { "at midnight" });
        println!("{label}: fills {:?}, trip {:+.6}", account.fills.iter().map(|f| (f.buy, f.price, f.maker, (f.time_ns - t0) as f64 / 1e9)).collect::<Vec<_>>(), want);
        assert_eq!(account.fills.len(), 2, "{label}: an entry and the exit");
        let (open, close) = (&account.fills[0], &account.fills[1]);
        assert!(open.buy != short && open.maker && close.buy == short && !close.maker && (close.price - exit).abs() < 1e-12
                && close.time_ns == t0 + if stop { 17 } else { 5 } * SECOND, "{label}: {open:?} {close:?}");
        assert!(account.quantity == 0.0 && account.cycles.len() == 1 && (account.cycles[0].pnl - want).abs() < 1e-9, "{label}: {:?} vs {want}", account.cycles);
        assert!(!stop || want < -0.01 * q * c, "{label}: the scenario loses more than the stop allows");
    }
}

/// The model itself, two-sided, on the two test days: the ledger closes, the position
/// stays within one stake either way, and both sides trade.
#[test]
fn two_sided_model_keeps_within_one_position() {
    for coin in ["MNT", "PAXG"] {
        let data = load(coin);
        let tape = data.tape(false, true);
        let base = Config { strategy: Strategy::Model(Policy { markout: false, ..Policy::default() }), trial_days: None, book_fills: true, post_only_exits: true, ..Config::reference() };
        for shorts in [false, true] {
            let account = data.replay(&tape, Config { shorts, ..base });
            let label = format!("{coin} shorts {shorts}");
            ledger_closes(&account, &label);
            let (buys, sells) = (account.fills.iter().filter(|f| f.buy && f.maker).count(), account.fills.iter().filter(|f| !f.buy && f.maker).count());
            println!("{label}: {} fills (maker buys {buys}, sells {sells}), {} trips, net {:+.4}, fees {:.4}, funding {:+.6}, placed {}, rejected {}, errors {:?}",
                     account.fills.len(), account.cycles.len(), account.cash, account.fees, account.funding_paid, account.placed, account.rejected, account.errors);
            assert!(account.quantity == 0.0, "{label}: flat after midnight");
        }
    }
}
