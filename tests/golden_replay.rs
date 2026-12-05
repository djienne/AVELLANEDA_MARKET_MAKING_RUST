//! The Rust paper exchange reproduces the Python reference replay (`backtest.replay`,
//! gap-aware) fill by fill on hub data, fed the parameter schedule Python replayed.
//! Cells: the markout-aware default (mostly abstains), the model without the markout term
//! at 1 s and 10 s, a GTC control, the fixed quote, and a longer-horizon cell.
//! Needs the hub archive at `$AVMM_HUB`.
use std::sync::Arc;

use avmm::calib::params::Params;
use avmm::data::hub::Hub;
use avmm::model::quote::Policy;
use avmm::sim::account::{run, Account, Config, Latency, Strategy};
use avmm::sim::tape::{prepare, FundingSource, Market, Span};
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

fn check(coin: &str) -> usize {
    let text = std::fs::read_to_string(format!("golden/fixtures/replay_{coin}.json")).expect("run golden/gen_replay.py");
    let fx: Fixture = serde_json::from_str(&text).unwrap();
    let hub = Hub::new(vec![std::env::var("AVMM_HUB").expect("AVMM_HUB: path of the hub archive").into()]);
    let (start, end) = (parse_iso(&fx.start).unwrap(), parse_iso(&fx.end).unwrap());
    let (start_ms, end_ms) = (start / 1_000_000, end / 1_000_000);
    let books = hub.books(&fx.coin, (start - 2 * SECOND) / 1_000_000, end_ms).unwrap();
    let trades = hub.trades(&fx.coin, start_ms, end_ms).unwrap();
    let funding = hub.funding(&fx.coin, start_ms, end_ms).unwrap();
    let schedule: Vec<Option<Arc<Params>>> = fx.schedule.iter().cloned().map(params).collect();
    let published: Vec<i64> = fx.published.iter().map(|t| parse_iso(t).unwrap()).collect();
    let span = Span { start_ns: start, end_ns: end, seed: true, terminal: true, funding: FundingSource::Settled(&funding),
                      previous_book_ns: None, reference_clock: true };
    let tape = prepare(&books, &trades, vec![schedule], &published, &span);
    let mut total = 0;
    for cell in &fx.cells {
        let base = Policy::default();
        let strategy = match cell.name.as_str() {
            "default" => Strategy::Model(base),
            "no_markout" | "control" => Strategy::Model(Policy { markout: false, ..base }),
            "g10_h60" => Strategy::Model(Policy { markout: false, gamma_usdc: 10.0, planning_seconds: 3600, ..base }),
            "fixed" => Strategy::FixedQuote,
            other => panic!("unknown cell {other}"),
        };
        let cfg = Config { strategy, latency: Latency::Fixed(cell.latency), post_only: cell.post_only, ..Config::reference() };
        let (mut market, mut accounts) = (Market::new(&format!("{coin}/USDC:USDC"), 1), vec![Account::new(cfg)]);
        let started = std::time::Instant::now();
        run(&mut market, &mut accounts, &tape);
        let (got, want, label) = (&accounts[0], &cell.result, format!("{coin} {} {}s", cell.name, cell.latency));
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
