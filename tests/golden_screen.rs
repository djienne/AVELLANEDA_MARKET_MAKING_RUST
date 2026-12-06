//! The Rust screen reproduces the saved Python screen v2 (2026-11-09, Oct 2 - Nov 4, split
//! Oct 20) market by market. Reads the observation cache at `$AVMM_OBS`, filling it from
//! the hub archive at `$AVMM_HUB` while those days are still retained.
use avmm::data::hub::Hub;
use avmm::run::screen::{screen, MarketScreen};
use avmm::store::obs::ObsStore;
use avmm::time::{parse_day, DAY};

fn close(got: f64, want: f64, tolerance: f64, what: &str) {
    assert!((got - want).abs() <= tolerance * want.abs().max(1.0), "{what}: got {got}, want {want}");
}

fn check(path: &std::path::Path) {
    let want: MarketScreen = serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
    let coin = want.coin.as_str();
    let hub = Hub::new(std::env::var("AVMM_HUB").map(|root| vec![root.into()]).unwrap_or_default());
    let store = ObsStore::new(std::env::var("AVMM_OBS").expect("AVMM_OBS: observation cache directory"));
    let (from, to, split) = (parse_day("2026-10-02").unwrap(), parse_day("2026-11-05").unwrap(), parse_day("2026-10-20").unwrap());
    let days: Vec<i64> = (0..(to - from) / DAY).map(|i| from + i * DAY).collect();
    let got = screen(&store, &hub, coin, &days, split, true).unwrap();
    assert_eq!((got.windows, &got.days), (want.windows, &want.days), "{coin}");
    close(got.touch_bp, want.touch_bp, 1e-12, "touch");
    close(got.tick_bp, want.tick_bp, 1e-12, "tick");
    close(got.maker_fee_bp, want.maker_fee_bp, 1e-12, "fee");
    assert_eq!(got.rows.len(), want.rows.len(), "{coin}");
    for (g, w) in got.rows.iter().zip(&want.rows) {
        assert_eq!((&g.side, g.d_bp, g.touch, g.horizon_s, &g.block, g.fills), (&w.side, w.d_bp, w.touch, w.horizon_s, &w.block, w.fills), "{coin}");
        close(g.mean_bp, w.mean_bp, 1e-9, "mean");
        close(g.se_bp, w.se_bp, 1e-9, "se");
        close(g.fills_per_day, w.fills_per_day, 1e-12, "fills per day");
    }
}

/// Every saved market under `$AVMM_SCREEN_GOLDEN` (default: the two kept in the repository;
/// all 98 were checked once on 2026-12-05, see README).
#[test]
fn markets_match_python_screen() {
    let dir = std::env::var("AVMM_SCREEN_GOLDEN").unwrap_or_else(|_| "golden/fixtures".into());
    let mut checked = 0;
    for entry in std::fs::read_dir(&dir).unwrap() {
        let path = entry.unwrap().path();
        if path.file_name().and_then(|n| n.to_str()).is_some_and(|n| n.starts_with("screen_v2_") && n.ends_with(".json")) {
            check(&path);
            checked += 1;
        }
    }
    println!("{checked} markets match the Python screen");
    assert!(checked >= 2);
}
