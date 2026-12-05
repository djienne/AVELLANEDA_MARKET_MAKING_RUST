//! Tick size and price rounding equal the Python reference bit for bit.
use avmm::hl::rules::{round_price, tick_size};

#[derive(serde::Deserialize)]
struct Case {
    price: f64,
    sz_decimals: u32,
    tick: f64,
    bid: f64,
    ask: f64,
}

#[test]
fn rules_match_python() {
    let text = std::fs::read_to_string("golden/fixtures/rules.json").expect("run golden/gen_rules.py");
    let cases: Vec<Case> = serde_json::from_str(&text).unwrap();
    assert!(cases.len() > 5_000);
    let mut bad = 0;
    for c in &cases {
        let got = (
            tick_size(c.price, c.sz_decimals).unwrap(),
            round_price(c.price, c.sz_decimals, true).unwrap(),
            round_price(c.price, c.sz_decimals, false).unwrap(),
        );
        if got != (c.tick, c.bid, c.ask) {
            bad += 1;
            if bad < 5 {
                eprintln!("p={} szd={} python=({}, {}, {}) rust={got:?}", c.price, c.sz_decimals, c.tick, c.bid, c.ask);
            }
        }
    }
    assert_eq!(bad, 0, "{bad} of {} cases differ", cases.len());
}
