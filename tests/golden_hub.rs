//! The hub reader returns the same events as the Python reference reader (`hl_reader.py`).
//! Needs the hub archive at `$AVMM_HUB` (compose.research.yml mounts it at /hub).
use avmm::data::hub::{Book, Hub};
use serde::Deserialize;
use serde_json::Value;

#[derive(Deserialize)]
struct Stream {
    rows: usize,
    sums: Vec<f64>,
    #[serde(default)]
    levels: usize,
    #[serde(default)]
    buys: usize,
    #[serde(default)]
    samples: Vec<Value>,
}

#[derive(Deserialize)]
struct Fixture {
    coin: String,
    start_ms: i64,
    end_ms: i64,
    books: Stream,
    trades: Stream,
    contexts: Stream,
    funding: Vec<(i64, f64)>,
}

/// Neumaier compensated sum: agrees with Python's exact `math.fsum` to about one ulp.
fn total(values: impl Iterator<Item = f64>) -> f64 {
    let (mut sum, mut carry) = (0.0f64, 0.0f64);
    for v in values {
        let next = sum + v;
        carry += if sum.abs() >= v.abs() { (sum - next) + v } else { (v - next) + sum };
        sum = next;
    }
    sum + carry
}

fn close(got: f64, want: f64) {
    assert!((got - want).abs() <= 1e-12 * want.abs().max(1.0), "got {got}, want {want}");
}

fn levels(book: &Book) -> (Vec<f64>, Vec<f64>) {
    let flat = |s: &avmm::data::hub::Side| (0..s.n).flat_map(|i| [s.px[i], s.sz[i]]).collect::<Vec<_>>();
    (flat(&book.bids), flat(&book.asks))
}

#[test]
fn hub_day_matches_python_reader() {
    let text = std::fs::read_to_string("golden/fixtures/hub_MNT_20261202.json").expect("run golden/gen_hub.py");
    let fx: Fixture = serde_json::from_str(&text).unwrap();
    let root = std::env::var("AVMM_HUB").expect("AVMM_HUB: path of the hub archive");
    let hub = Hub::new(vec![root.into()]);

    let books = hub.books(&fx.coin, fx.start_ms, fx.end_ms).unwrap();
    assert_eq!(books.len(), fx.books.rows);
    assert_eq!(books.iter().map(|b| b.bids.n + b.asks.n).sum::<usize>(), fx.books.levels);
    close(total(books.iter().map(|b| b.bids.px[0])), fx.books.sums[0]);
    close(total(books.iter().map(|b| b.asks.px[0])), fx.books.sums[1]);
    close(total(books.iter().map(|b| b.bids.sz[0])), fx.books.sums[2]);
    close(total(books.iter().map(|b| b.asks.sz[0])), fx.books.sums[3]);
    assert!(fx.books.samples.len() > 20);
    for sample in &fx.books.samples {
        let received = sample["received_ns"].as_i64().unwrap();
        let book = books.iter().find(|b| b.received_ns == received).expect("sampled book");
        assert_eq!(book.exchange_ms, sample["exchange_ms"].as_i64());
        let row = &sample["rows"][0];
        let want = |side: &str| (0..5).flat_map(|i| [row[format!("{side}_price_{i}")].as_f64(), row[format!("{side}_size_{i}")].as_f64()])
            .flatten().collect::<Vec<_>>();
        assert_eq!(levels(book), (want("bid"), want("ask")));
    }

    let trades = hub.trades(&fx.coin, fx.start_ms, fx.end_ms).unwrap();
    assert_eq!(trades.len(), fx.trades.rows);
    assert_eq!(trades.iter().filter(|t| t.buy).count(), fx.trades.buys);
    close(total(trades.iter().map(|t| t.px * t.sz)), fx.trades.sums[0]);
    close(total(trades.iter().map(|t| t.sz)), fx.trades.sums[1]);
    close(total(trades.iter().map(|t| t.exchange_ms as f64)), fx.trades.sums[2]);
    assert!(fx.trades.samples.len() > 10);
    for sample in &fx.trades.samples {
        for row in sample["rows"].as_array().unwrap() {
            let tid: u64 = row["trade_id"].as_str().unwrap().parse().unwrap();
            let trade = trades.iter().find(|t| t.tid == tid).expect("sampled trade");
            assert_eq!((trade.px, trade.sz, trade.buy, trade.exchange_ms),
                       (row["price"].as_f64().unwrap(), row["size"].as_f64().unwrap(),
                        row["side"] == "buy", row["exchange_timestamp"].as_i64().unwrap()));
        }
    }

    let contexts = hub.contexts(&fx.coin, fx.start_ms, fx.end_ms).unwrap();
    assert_eq!(contexts.len(), fx.contexts.rows);
    close(total(contexts.iter().map(|c| c.funding.unwrap())), fx.contexts.sums[0]);
    close(total(contexts.iter().map(|c| c.mark)), fx.contexts.sums[1]);
    close(total(contexts.iter().map(|c| c.oracle.unwrap())), fx.contexts.sums[2]);

    let funding = hub.funding(&fx.coin, fx.start_ms, fx.end_ms).unwrap();
    assert_eq!(funding.iter().map(|f| (f.exchange_ms, f.rate)).collect::<Vec<_>>(), fx.funding);
}
