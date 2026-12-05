//! The Rust estimator reproduces the Python reference (`calculate_avellaneda_parameters.estimate`)
//! on hub data: same windows, gates, markout and volatility; A and k at least as likely.
//! Needs the hub archive at `$AVMM_HUB`.
use avmm::calib::grid::{mid_grid, quotes, trade_obs, Top};
use avmm::calib::intensity::{mean_nll, Intensity};
use avmm::calib::params::{estimate, Inputs, Params, STEP};
use avmm::calib::windows::window_depths;
use avmm::data::hub::Hub;
use avmm::time::{ceil_to, floor_to, parse_iso, DAY, SECOND};
use serde::Deserialize;

#[derive(Deserialize)]
struct Depths {
    bid: Vec<f64>,
    ask: Vec<f64>,
}

#[derive(Deserialize)]
struct WindowsFx {
    rows: usize,
    coverage: f64,
    moves: usize,
    sums: Vec<f64>,
    depths: Depths,
    sample: Vec<(i64, f64, f64, f64, Option<f64>)>,
}

#[derive(Deserialize)]
struct Mid5 {
    rows: usize,
    valid: usize,
    sum: f64,
}

#[derive(Deserialize)]
struct Case {
    asof: String,
    params: Params,
    windows: WindowsFx,
    mid5: Mid5,
}

fn close(got: f64, want: f64, tolerance: f64) {
    assert!((got - want).abs() <= tolerance * want.abs().max(1e-300), "got {got}, want {want}");
}

fn check_side(got: &Intensity, want: &Intensity, depths: &[f64], tick: f64) {
    assert_eq!((got.windows, got.crossings, got.min_delta, got.max_delta, got.quantity),
               (want.windows, want.crossings, want.min_delta, want.max_delta, want.quantity));
    assert_eq!((&got.calibration.delta, &got.calibration.observed), (&want.calibration.delta, &want.calibration.observed));
    assert_eq!(got.markout.delta, want.markout.delta);
    for (g, w) in got.markout.value.iter().zip(&want.markout.value) {
        assert!((g - w).abs() <= 1e-12 * tick, "markout {g} vs {w}");
    }
    // Maximum likelihood: the Newton solution must be at least as likely as L-BFGS-B's.
    let (ours, theirs) = (mean_nll(depths, tick, STEP as f64, got.a, got.k), mean_nll(depths, tick, STEP as f64, want.a, want.k));
    assert!(ours <= theirs + 1e-13, "nll {ours} > {theirs}");
    // L-BFGS-B stops on its default tolerances along a flat ridge: k is off by up to ~4e-4.
    close(got.a, want.a, 1e-3);
    close(got.k, want.k, 1e-3);
    for (g, w) in got.calibration.predicted.iter().zip(&want.calibration.predicted) {
        close(*g, *w, 2e-3);
    }
    println!("    A {:.6e} vs {:.6e}, k {:.4} vs {:.4}, nll gain {:.2e}", got.a, want.a, got.k, want.k, theirs - ours);
}

fn check(coin: &str) {
    let text = std::fs::read_to_string(format!("golden/fixtures/calib_{coin}.json")).expect("run golden/gen_calib.py");
    let cases: Vec<Case> = serde_json::from_str(&text).unwrap();
    let hub = Hub::new(vec![std::env::var("AVMM_HUB").expect("AVMM_HUB: path of the hub archive").into()]);
    for case in &cases {
        let (asof, want) = (parse_iso(&case.asof).unwrap(), &case.params);
        let (start_ms, end_ms) = ((asof - DAY) / 1_000_000, asof / 1_000_000);
        let loading = std::time::Instant::now();
        let tops: Vec<Top> = hub.books(coin, start_ms, end_ms).unwrap().iter().map(Top::from).collect();
        let trades = hub.trades(coin, start_ms, end_ms).unwrap();
        let contexts = hub.contexts(coin, end_ms - 600_000, end_ms).unwrap();
        let market = hub.market(coin, asof).unwrap();
        let loaded = loading.elapsed();
        let fitting = std::time::Instant::now();
        let got = estimate(&want.pair, &Inputs { tops: &tops, trades: &trades, contexts: &contexts, market: &market }, asof, 50.0, false).unwrap();
        println!("{coin} {}: load {loaded:.2?}, estimate {:.2?} (Python: {} books)", case.asof, fitting.elapsed(), tops.len());

        // Windows and the 5-s grid the estimator was fitted on.
        let q = quotes(&tops, asof - DAY, asof);
        let (data_start, data_end) = ((asof - DAY).max(q[0].event_ns), q[q.len() - 1].event_ns);
        let mid5 = mid_grid(&q, ceil_to(data_start, 5 * SECOND), floor_to(data_end, 5 * SECOND), 5 * SECOND).mid;
        let seen: Vec<f64> = mid5.iter().copied().filter(|m| !m.is_nan()).collect();
        assert_eq!((mid5.len(), seen.len()), (case.mid5.rows, case.mid5.valid));
        close(seen.iter().sum(), case.mid5.sum, 1e-11);
        let width = STEP * SECOND;
        let seconds = mid_grid(&q, ceil_to(data_start, width), floor_to(data_end, width), SECOND);
        let w = window_depths(&seconds, &trade_obs(&trades, data_start, asof), data_start, data_end, want.quantity, STEP).unwrap();
        assert_eq!(w.start_ns.len(), case.windows.rows);
        assert_eq!(w.coverage, case.windows.coverage);
        assert_eq!((&w.bid_depth, &w.ask_depth), (&case.windows.depths.bid, &case.windows.depths.ask));
        assert_eq!(w.mid_move.iter().filter(|m| !m.is_nan()).count(), case.windows.moves);
        close(w.mid.iter().sum(), case.windows.sums[0], 1e-11);
        for (i, sample) in case.windows.sample.iter().enumerate() {
            let row = i * 97;
            let mv = (!w.mid_move[row].is_nan()).then_some(w.mid_move[row]);
            assert_eq!((w.start_ns[row], w.mid[row], w.bid_depth[row], w.ask_depth[row], mv), *sample);
        }

        // Gates and bookkeeping are exact.
        assert!(got.data_valid && want.data_valid && got.reasons.is_empty());
        assert_eq!((got.data_start, got.data_end, got.trade_data_end, got.expires_at, got.timestamp),
                   (want.data_start, want.data_end, want.trade_data_end, want.expires_at, want.timestamp));
        assert_eq!((got.reference_mid, got.quantity, got.funding_rate, got.coverage, got.intensity_coverage),
                   (want.reference_mid, want.quantity, want.funding_rate, want.coverage, want.intensity_coverage));
        assert_eq!((got.observed_price_seconds, got.observed_exposure_seconds, got.rejected_clocks.orderbooks, got.rejected_clocks.trades),
                   (want.observed_price_seconds, want.observed_exposure_seconds, want.rejected_clocks.orderbooks, want.rejected_clocks.trades));
        assert_eq!(got.market, want.market);

        // Volatility: numpy and libm logarithms may differ in the last bit.
        let (gv, wv) = (&got.volatility, &want.volatility);
        assert_eq!((gv.origin, gv.diagnostics.returns, gv.diagnostics.coverage, gv.cumulative_log_variance.len()),
                   (wv.origin, wv.diagnostics.returns, wv.diagnostics.coverage, wv.cumulative_log_variance.len()));
        close(gv.diagnostics.ewma_variance_per_sample, wv.diagnostics.ewma_variance_per_sample, 1e-9);
        close(gv.cumulative_log_variance[720], wv.cumulative_log_variance[720], 1e-9);
        close(gv.sigma_daily, wv.sigma_daily, 1e-9);

        let tick = want.intensity.bid.min_delta;
        check_side(&got.intensity.bid, &want.intensity.bid, &w.bid_depth, tick);
        check_side(&got.intensity.ask, &want.intensity.ask, &w.ask_depth, tick);
    }
}

#[test]
fn mnt_matches_python() {
    check("MNT");
}

#[test]
fn paxg_matches_python() {
    check("PAXG");
}
