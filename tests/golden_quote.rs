//! The Rust policy reproduces Python's `quote_decision` on real books and Python-estimated
//! parameters: same action and price, value to rounding. Variants strip or invert the
//! markout and vary fee, risk, horizon, funding, inventory and holding time, so every
//! action is exercised (real markout-aware parameters alone would mostly wait).
use std::collections::HashMap;

use avmm::calib::params::Params;
use avmm::data::hub::{Book, Side, DEPTH};
use avmm::model::quote::{quote_decision, Action, Policy};
use avmm::model::two_sided::decide;
use serde::Deserialize;

#[derive(Deserialize)]
struct BookFx {
    event_ms: i64,
    received_ns: i64,
    bids: Vec<[f64; 2]>,
    asks: Vec<[f64; 2]>,
}

#[derive(Deserialize)]
struct Out {
    action: Option<String>,
    price: Option<f64>,
    quantity: Option<f64>,
    value: Option<f64>,
    reason: Option<String>,
    error: Option<String>,
}

#[derive(Deserialize)]
struct Case {
    coin: String,
    set: usize,
    book: usize,
    now_ns: i64,
    quantity: f64,
    remaining: f64,
    stake: f64,
    planning: i64,
    gamma: f64,
    markout: String,
    maker_fee: Option<f64>,
    funding: Option<f64>,
    out: Out,
}

#[derive(Deserialize)]
struct Fixture {
    books: Vec<BookFx>,
    cases: Vec<Case>,
}

#[derive(Deserialize)]
struct Calib {
    params: Params,
}

fn side(levels: &[[f64; 2]]) -> Side {
    let mut side = Side { n: levels.len().min(DEPTH), px: [0.0; DEPTH], sz: [0.0; DEPTH] };
    for (i, level) in levels.iter().take(DEPTH).enumerate() {
        (side.px[i], side.sz[i]) = (level[0], level[1]);
    }
    side
}

#[test]
fn decisions_match_python() {
    let read = |name: &str| std::fs::read_to_string(format!("golden/fixtures/{name}.json")).expect("run the golden generators");
    let fixture: Fixture = serde_json::from_str(&read("quote")).unwrap();
    let sets: HashMap<&str, Vec<Calib>> = ["MNT", "PAXG"].into_iter().map(|c| (c, serde_json::from_str(&read(&format!("calib_{c}"))).unwrap())).collect();
    let (mut seen, mut worst): (HashMap<String, usize>, f64) = (HashMap::new(), 0.0);
    for (number, case) in fixture.cases.iter().enumerate() {
        let mut p = sets[case.coin.as_str()][case.set].params.clone();
        if let Some(fee) = case.maker_fee {
            p.market.maker_fee = fee;
        }
        if let Some(funding) = case.funding {
            p.funding_rate = funding;
        }
        if case.markout == "plus" {
            for model in [&mut p.intensity.bid, &mut p.intensity.ask] {
                model.markout.value = model.markout.delta.iter().map(|d| 0.5 * d).collect();
            }
        }
        let policy = Policy { gamma_usdc: case.gamma, planning_seconds: case.planning, markout: case.markout != "zero", lock_seconds: 900, stake: case.stake };
        let fx = &fixture.books[case.book];
        let book = Book { exchange_ms: Some(fx.event_ms), received_ns: fx.received_ns, bids: side(&fx.bids), asks: side(&fx.asks) };
        let got = quote_decision(&p, &policy, &book, case.now_ns, case.quantity, case.remaining);
        // The two-sided policy without shorts is this policy: same quote, same value.
        let one_sided = decide(&p, &policy, &book, case.now_ns, case.quantity, case.remaining, false);
        let want = &case.out;
        if let Some(error) = &want.error {
            assert_eq!(got.as_ref().err().map(|e| e.to_string()).as_deref(), Some(error.as_str()), "case {number}");
            assert_eq!(one_sided.err().map(|e| e.to_string()).as_deref(), Some(error.as_str()), "case {number}: two-sided without shorts");
            *seen.entry("error".into()).or_default() += 1;
            continue;
        }
        let got = got.unwrap_or_else(|e| panic!("case {number}: {e:#}"));
        let action = match got.action { Action::Wait => "wait", Action::Buy => "buy", Action::Sell => "sell", Action::Liquidate => "liquidate" };
        assert_eq!((action, got.price, got.quantity, got.reason.as_str()),
                   (want.action.as_deref().unwrap(), want.price, want.quantity.unwrap(), want.reason.as_deref().unwrap()), "case {number}");
        let (value, reference) = (got.value, want.value.unwrap());
        let error = (value - reference).abs() / reference.abs().max(1e-6);
        assert!(error < 1e-9, "case {number}: value {value} vs {reference}");
        worst = worst.max(error);
        let quotes = one_sided.unwrap_or_else(|e| panic!("case {number}, two-sided without shorts: {e:#}"));
        let same = match got.action {
            Action::Wait => (None, None, None),
            Action::Buy => (got.price, None, None),
            Action::Sell => (None, got.price, None),
            Action::Liquidate => (None, None, got.price),
        };
        assert_eq!((quotes.bid, quotes.ask, quotes.liquidate), same, "case {number}: two-sided without shorts");
        assert!((quotes.value - value).abs() <= 1e-9 * value.abs().max(1e-6), "case {number}: two-sided without shorts values {} vs {value}", quotes.value);
        *seen.entry(action.into()).or_default() += 1;
    }
    println!("{} cases, actions {seen:?}, worst relative value error {worst:.1e}", fixture.cases.len());
    // Parity over waits alone would prove nothing.
    for action in ["buy", "sell", "liquidate", "wait", "error"] {
        assert!(seen.get(action).copied().unwrap_or(0) >= 100, "{action}: {seen:?}");
    }
}
