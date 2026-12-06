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

type Sets = HashMap<&'static str, Vec<Calib>>;

fn load() -> (Fixture, Sets) {
    let read = |name: &str| std::fs::read_to_string(format!("golden/fixtures/{name}.json")).expect("run the golden generators");
    (serde_json::from_str(&read("quote")).unwrap(),
     ["MNT", "PAXG"].into_iter().map(|c| (c, serde_json::from_str(&read(&format!("calib_{c}"))).unwrap())).collect())
}

/// Parameters, policy and book of one case.
fn inputs(fixture: &Fixture, sets: &Sets, case: &Case) -> (Params, Policy, Book) {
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
    (p, policy, Book { exchange_ms: Some(fx.event_ms), received_ns: fx.received_ns, bids: side(&fx.bids), asks: side(&fx.asks) })
}

/// With shorts on, on the same real books and parameters: the plan is worth at least the
/// flat/long one, quotes stand on their own side of mid, and a short is managed the way
/// a long is, mirrored (cover at the asks, exit on a bid, never sell more).
#[test]
fn shorts_on_real_books() {
    let (fixture, sets) = load();
    let (mut both, mut asks_only, mut exits, mut covers, mut waits, mut thin) = (0, 0, 0, 0, 0, 0);
    for (number, case) in fixture.cases.iter().enumerate().filter(|(_, case)| case.out.error.is_none()) {
        let (p, policy, book) = inputs(&fixture, &sets, case);
        let mid = book.mid();
        let plan = |position: f64, shorts: bool| decide(&p, &policy, &book, case.now_ns, position, case.remaining, shorts);
        let (one, two) = (plan(case.quantity, false).unwrap(), plan(case.quantity, true).unwrap());
        assert!(two.value >= one.value - 1e-12, "case {number}: more choice, less value ({} vs {})", two.value, one.value);
        if case.quantity == 0.0 {
            assert!(two.bid.is_none_or(|bid| bid < mid) && two.ask.is_none_or(|ask| ask > mid) && two.liquidate.is_none(), "case {number}: {two:?}");
            both += usize::from(two.bid.is_some() && two.ask.is_some());
            asks_only += usize::from(two.bid.is_none() && two.ask.is_some());
            continue;
        }
        // The same size held short. The visible asks may not hold it, as the bids did.
        let level = (0..book.asks.n).find(|i| (0..=*i).map(|j| book.asks.sz[j]).sum::<f64>() >= case.quantity - 1e-12).map(|i| book.asks.px[i]);
        let (Some(level), short) = (level, plan(-case.quantity, true)) else {
            thin += 1;
            continue;
        };
        let short = short.unwrap_or_else(|e| panic!("case {number}, short: {e:#}"));
        assert!(short.ask.is_none() && short.quantity == case.quantity, "case {number}: {short:?}");
        match (short.bid, short.liquidate) {
            (Some(bid), None) => { assert!(bid < mid && case.remaining > 0.0, "case {number}: {short:?}"); exits += 1 }
            (None, Some(price)) => { assert_eq!(price, level, "case {number}: cover price"); covers += 1 }
            (None, None) => { assert!(case.remaining > 0.0, "case {number}: past the holding limit a short is covered"); waits += 1 }
            _ => panic!("case {number}: {short:?}"),
        }
    }
    println!("flat: {both} with both quotes, {asks_only} with an ask only; short: {exits} bids, {covers} covers, {waits} waits, {thin} without ask depth");
    assert!(both >= 50 && exits >= 50 && covers >= 50, "the two-sided paths were not exercised");
}

#[test]
fn decisions_match_python() {
    let (fixture, sets) = load();
    let (mut seen, mut worst): (HashMap<String, usize>, f64) = (HashMap::new(), 0.0);
    for (number, case) in fixture.cases.iter().enumerate() {
        let (p, policy, book) = inputs(&fixture, &sets, case);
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
