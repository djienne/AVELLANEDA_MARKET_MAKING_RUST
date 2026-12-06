//! The Rust paper exchange reproduces the Python reference replay (`backtest.replay`,
//! gap-aware) fill by fill on hub data, fed the parameter schedule Python replayed.
//! Cells: the markout-aware default (mostly abstains), the model without the markout term
//! at 1 s and 10 s, a GTC control, the fixed quote, and a longer-horizon cell.
//! Needs the hub archive at `$AVMM_HUB`.
use std::sync::Arc;

use avmm::calib::params::Params;
use avmm::data::hub::{Book, Ctx, Funding, Hub, Trade};
use avmm::model::quote::Policy;
use avmm::sim::account::{run, Account, Config, Latency, Queue, Strategy};
use avmm::sim::tape::{prepare, FundingSource, Market, Span, Tape, LATE};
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

/// Cash is the signed notional of the fills less fees and funding, and the account is never short.
fn ledger_closes(account: &Account, label: &str) {
    let (mut cash, mut quantity) = (-account.funding_paid, 0.0);
    for fill in &account.fills {
        cash += if fill.buy { -1.0 } else { 1.0 } * fill.quantity * fill.price - fill.fee;
        quantity += if fill.buy { fill.quantity } else { -fill.quantity };
        assert!(quantity > -1e-9, "{label}: short {quantity}");
        assert!(quantity * fill.price <= 50.0 + 1e-9, "{label}: holds more than the stake");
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
