//! The dry-run grid on hub data (MNT, 2026-12-02 and -03). Needs `$AVMM_HUB`.
//!
//! 1. A follower that restarts from its checkpoint and then advances in irregular steps,
//!    seeing no row before it is published, ends in the same state and writes the same
//!    ledger as one backtest. That is also the proof that refits use nothing received
//!    after their cutoff: the backtest holds up to an hour of later rows in memory.
//! 2. Accounts survive the daily liquidation: day 2 of a two-day run trades like a run
//!    that starts on day 2.
use std::path::{Path, PathBuf};

use avmm::data::hub::Hub;
use avmm::run::grid::{Cell, Grid, Scenario, Spec};
use avmm::sim::account::{Latency, Queue};
use avmm::sim::tape::LATE;
use avmm::store::obs::ObsStore;
use avmm::time::{parse_iso, DAY, HOUR, MINUTE, SECOND};

fn spec(start: &str) -> Spec {
    let base = Spec::default_grid(vec!["MNT".into()], start, false);
    let cells: Vec<Cell> = base.cells.into_iter().filter(|c| ["base", "rho1", "markout60s", "no_markout", "keep_quote"].contains(&c.name.as_str())).collect();
    assert_eq!(cells.len(), 5);
    let scenario = |name: &str, queue, latency| Scenario { name: name.into(), queue, latency, book_fills: name.starts_with("pessimistic") };
    Spec { cells, scenarios: vec![scenario("pessimistic_1s", Queue::RiskAverse, Latency::Fixed(1.0)),
                                  scenario("optimistic_1s", Queue::FrontOfQueue, Latency::Fixed(1.0)),
                                  scenario("pessimistic_jitter", Queue::RiskAverse, Latency::LogNormal { median: 0.95, sigma: 0.25 })], ..base }
}

fn fresh(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("avmm-grid-{}-{name}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    dir
}

/// Advance to `goal` with every archive row visible (a backtest).
fn backtest(grid: &mut Grid, hub: &Hub, store: &ObsStore, goal: i64) {
    while grid.cursor() < goal {
        let failures = grid.step(hub, store, |_| Ok((goal, i64::MAX / 2))).unwrap();
        assert!(failures.is_empty(), "{failures:?}");
    }
}

fn state(grid: &Grid) -> String {
    serde_json::to_string(&grid.coins[0].state).unwrap()
}

fn ledger(dir: &Path, table: &str, day: &str) -> Vec<String> {
    let mut lines: Vec<String> = std::fs::read_to_string(dir.join(format!("journal/{table}/{day}.jsonl"))).unwrap_or_default().lines().map(String::from).collect();
    lines.sort();
    lines
}

#[test]
fn follower_equals_backtest_and_days_are_independent() {
    let hub = Hub::new(vec![std::env::var("AVMM_HUB").expect("AVMM_HUB: path of the hub archive").into()]);
    let store = ObsStore::new(std::env::var("AVMM_OBS").map_or_else(|_| fresh("obs"), PathBuf::from));
    let at = |text: &str| parse_iso(text).unwrap();
    let (resume, compare, end) = (at("2026-12-02T23:00:00+00:00"), at("2026-12-03T00:30:00+00:00"), at("2026-12-04T00:00:00+00:00"));
    let tables = ["fills", "cycles", "calibration", "equity", "days"];

    let started = std::time::Instant::now();
    let dir_a = fresh("backtest");
    let mut a = Grid::open(&dir_a, Some(spec("2026-12-02"))).unwrap();
    backtest(&mut a, &hub, &store, compare);
    let (state_a, ledger_a): (String, Vec<_>) = (state(&a), tables.iter().map(|t| ledger(&dir_a, t, "2026-12-03")).collect());
    let day_one = &a.coins[0].state.slots;
    let fills_one: u32 = day_one.iter().map(|s| s.history[0].fills).sum();
    println!("backtest to 00:30 of day 2: {:.1?}; day 1: {fills_one} fills over {} accounts; {} late of {} events",
             started.elapsed(), day_one.len(), a.coins[0].state.late, a.coins[0].state.events);
    assert!(fills_one >= 100, "equality of nearly empty ledgers proves little");
    assert!(dir_a.join("tables/fills/date=2026-12-02.parquet").is_file(), "the closed day became a table");
    assert!(!dir_a.join("journal/fills/2026-12-02.jsonl").exists());

    // The follower: checkpoint at 23:00, a new process, then 20-90 s steps across midnight,
    // each seeing only rows received up to 2 s past its target.
    let dir_b = fresh("follow");
    let mut b = Grid::open(&dir_b, Some(spec("2026-12-02"))).unwrap();
    backtest(&mut b, &hub, &store, resume);
    assert!(Grid::open(&dir_b, None).is_err(), "a second writer on a grid is refused");
    assert_eq!(avmm::run::grid::read(&dir_b).unwrap().1[0].cursor_ns, resume, "a reader needs no lock");
    drop(b);
    let mut b = Grid::open(&dir_b, None).unwrap();
    let (mut target, mut steps, mut seed) = (resume, 0, 12345u64);
    while target < compare {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        target = (target + (20 + (seed >> 33) % 71) as i64 * SECOND + (seed >> 40) as i64 % SECOND).min(compare);
        let failures = b.step(&hub, &store, |_| Ok((target, target + LATE))).unwrap();
        assert!(failures.is_empty(), "{failures:?}");
        steps += 1;
    }
    println!("follower: {steps} steps from 23:00 to 00:30");
    for (table, want) in tables.iter().zip(&ledger_a) {
        let got = ledger(&dir_b, table, "2026-12-03");
        println!("  {table}: {} lines on day 2", got.len());
        assert_eq!(&got, want, "{table}: the follower's ledger differs from the backtest's");
    }
    assert_eq!(state(&b), state_a, "the follower's state differs from the backtest's");
    assert!(ledger_a[2].len() == 4 && !ledger_a[3].is_empty(), "two refits x two markout horizons, and equity rows, were compared");
    assert_eq!(a.spec.created, b.spec.created);

    // Day 2 against a run that starts on day 2. The first minutes may differ (a re-entry
    // lock or a parameter set carried over midnight); fixed-latency accounts then agree.
    backtest(&mut a, &hub, &store, end);
    let dir_c = fresh("day2");
    let mut c = Grid::open(&dir_c, Some(spec("2026-12-03"))).unwrap();
    backtest(&mut c, &hub, &store, end);
    let late_fills = |dir: &Path| -> Vec<String> {
        let (batches, _) = avmm::store::parquet::read(&dir.join("tables/fills/date=2026-12-03.parquet")).unwrap();
        let mut rows = Vec::new();
        for batch in &batches {
            let text = |name: &str| arrow_array::cast::AsArray::as_string::<i32>(batch.column_by_name(name).unwrap()).clone();
            let int = |name: &str| arrow_array::cast::AsArray::as_primitive::<arrow_array::types::Int64Type>(batch.column_by_name(name).unwrap()).clone();
            let float = |name: &str| arrow_array::cast::AsArray::as_primitive::<arrow_array::types::Float64Type>(batch.column_by_name(name).unwrap()).clone();
            let (cell, scenario, time, price, quantity) = (text("cell"), text("scenario"), int("time_ns"), float("price"), float("quantity"));
            for i in 0..batch.num_rows() {
                if time.value(i) >= at("2026-12-03T01:00:00+00:00") && !scenario.value(i).contains("jitter") {
                    rows.push(format!("{} {} {} {} {}", cell.value(i), scenario.value(i), time.value(i), price.value(i), quantity.value(i)));
                }
            }
        }
        rows.sort();
        rows
    };
    let (continued, restarted) = (late_fills(&dir_a), late_fills(&dir_c));
    let common = continued.iter().filter(|row| restarted.binary_search(row).is_ok()).count();
    println!("day 2 after 01:00, fixed latency: {} fills continued, {} restarted, {common} identical; total {:.1?}", continued.len(), restarted.len(), started.elapsed());
    assert!(continued.len() >= 50, "day 2 must trade for this to mean anything");
    assert_eq!(continued, restarted, "day 2 depends on day 1 beyond the first hour");
    assert_eq!((a.cursor(), end % DAY, MINUTE, HOUR), (end, 0, 60 * SECOND, 60 * MINUTE));
    for dir in [dir_a, dir_b, dir_c] {
        std::fs::remove_dir_all(dir).unwrap();
    }
}
