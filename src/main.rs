use std::path::PathBuf;

use anyhow::{Context, Result};
use avmm::calib::params::estimate_hub;
use avmm::data::hub::Hub;
use avmm::run::grid::{self, live_target, write_atomic, Grid, Spec};
use avmm::run::report::{self, Status};
use avmm::run::screen::{screen, summary, MarketScreen};
use avmm::store::obs::ObsStore;
use avmm::time::{floor_to, format_iso, now_ns, parse_day, parse_iso, DAY, HOUR, MINUTE};
use clap::{Parser, Subcommand};
use rayon::prelude::*;

/// Avellaneda–Stoikov research market maker for Hyperliquid perps (paper only).
#[derive(Parser)]
#[command(version, about)]
struct Cli {
    /// Hub archive roots (the live hub mount, preserved copies), comma-separated.
    #[arg(long, env = "AVMM_HUB", value_delimiter = ',', global = true)]
    hub: Vec<PathBuf>,
    /// Cache of per-day observations (one-second mids and trades).
    #[arg(long, env = "AVMM_OBS", default_value = "runtime/obs", global = true)]
    obs: PathBuf,
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Estimate A, k, markout and volatility for one coin from the 24 h before a cutoff.
    Calibrate {
        coin: String,
        /// RFC 3339 cutoff; default now.
        #[arg(long)]
        asof: Option<String>,
        #[arg(long, default_value_t = 50.0)]
        stake: f64,
    },
    /// Rank perps by fee-net maker fill value on historical days: once over
    /// `--from/--split/--to`, or as a service with `--every-hours`.
    Screen {
        /// First day, YYYY-MM-DD.
        #[arg(long, required_unless_present = "every_hours")]
        from: Option<String>,
        /// First holdout day.
        #[arg(long, required_unless_present = "every_hours")]
        split: Option<String>,
        /// Day after the last day.
        #[arg(long, required_unless_present = "every_hours")]
        to: Option<String>,
        /// Subset of coins; default every perp in the archive.
        #[arg(long, value_delimiter = ',')]
        coins: Vec<String>,
        #[arg(long, default_value = "runtime/screen")]
        out: PathBuf,
        /// Parallel readers of the hub mount.
        #[arg(long, default_value_t = 8)]
        jobs: usize,
        /// Service: screen the last `--days` complete days now and again every this many
        /// hours, the last `--holdout` of them as the holdout. Each run also caches the
        /// new day's observations of every coin, which outlive the hub's retention.
        #[arg(long)]
        every_hours: Option<f64>,
        #[arg(long, default_value_t = 90)]
        days: i64,
        #[arg(long, default_value_t = 14)]
        holdout: i64,
        /// Service: mirror the archive hours of `--preserve-coins` into this directory.
        #[arg(long)]
        preserve: Option<PathBuf>,
        #[arg(long, value_delimiter = ',')]
        preserve_coins: Vec<String>,
    },
    /// Run the dry-run grid: simulated accounts advanced through the hub archive, from a
    /// past day up to what the hub has published, then on as it publishes. Stops at
    /// `--until` (a backtest); otherwise runs until stopped and resumes where it left off.
    Follow {
        /// Grid directory: its specification, checkpoint, journal, tables and report.
        #[arg(long, default_value = "runtime/grid")]
        dir: PathBuf,
        /// New grid: the short list of coins, with the default cells and scenarios.
        #[arg(long, value_delimiter = ',')]
        coins: Vec<String>,
        /// New grid: first UTC day, YYYY-MM-DD.
        #[arg(long)]
        from: Option<String>,
        /// New grid: every cell runs the two-sided policy (long or short one position).
        #[arg(long)]
        shorts: bool,
        /// New grid: a full specification (coins, start, stake, cells, scenarios) as JSON.
        #[arg(long)]
        spec: Option<PathBuf>,
        /// Stop at this UTC day, YYYY-MM-DD.
        #[arg(long)]
        until: Option<String>,
        /// A coin this many minutes behind the hub, and not catching up, is unhealthy.
        #[arg(long, default_value_t = 15)]
        max_lag_minutes: i64,
        /// Coins advanced in parallel; default one per core.
        #[arg(long)]
        jobs: Option<usize>,
    },
    /// Print the grid's report.
    Report {
        #[arg(long, default_value = "runtime/grid")]
        dir: PathBuf,
    },
    /// Exit 0 if the service that writes `<dir>/status.json` is working as expected.
    Health {
        #[arg(long, default_value = "runtime/grid")]
        dir: PathBuf,
    },
}

/// One screen of `coins` (default: every perp) written to `out`. Returns markets and coins that failed.
fn run_screen(hub: &Hub, store: &ObsStore, coins: &[String], (from, split, to): (i64, i64, i64), out: &std::path::Path) -> Result<(usize, usize)> {
    let days: Vec<i64> = (0..(to - from) / DAY).map(|i| from + i * DAY).collect();
    let coins = if coins.is_empty() { hub.perps()? } else { coins.to_vec() };
    let results: Vec<(String, Result<MarketScreen>)> = coins.par_iter().map(|coin| {
        let result = screen(store, hub, coin, &days, split, false);
        eprintln!("{coin}: {}", result.as_ref().map_or_else(|e| format!("error: {e:#}"), |r| format!("{} windows, {} days skipped", r.windows, r.skipped.len())));
        (coin.clone(), result)
    }).collect();
    let markets: Vec<&MarketScreen> = results.iter().filter_map(|(_, r)| r.as_ref().ok()).collect();
    let errors: Vec<(&String, String)> = results.iter().filter_map(|(c, r)| Some((c, format!("{:#}", r.as_ref().err()?)))).collect();
    let text = format!("Days {} to {} (holdout from {})\n\n{}\n{} markets screened, {} errors\n", &format_iso(from)[..10], &format_iso(to - DAY)[..10],
                       &format_iso(split)[..10], summary(&markets), markets.len(), errors.len());
    std::fs::create_dir_all(out)?;
    write_atomic(&out.join("markets.json"), &serde_json::to_string(&markets)?)?;
    write_atomic(&out.join("errors.json"), &serde_json::to_string_pretty(&errors)?)?;
    write_atomic(&out.join("summary.txt"), &text)?;
    print!("{text}");
    Ok((markets.len(), errors.len()))
}

fn read_status(dir: &std::path::Path) -> Result<Status> {
    let path = dir.join("status.json");
    serde_json::from_str(&std::fs::read_to_string(&path).with_context(|| path.display().to_string())?).context("status.json")
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    let roots = cli.hub.clone();
    let hub = Hub::new(cli.hub);
    match cli.command {
        Command::Calibrate { coin, asof, stake } => {
            let asof = asof.map_or(Ok(now_ns()), |text| parse_iso(&text))?;
            println!("{}", serde_json::to_string_pretty(&estimate_hub(&hub, &coin, asof, stake)?)?);
        }
        Command::Screen { from, split, to, coins, out, jobs, every_hours, days, holdout, preserve, preserve_coins } => {
            rayon::ThreadPoolBuilder::new().num_threads(jobs).build_global()?;
            let store = ObsStore::new(cli.obs);
            let Some(hours) = every_hours else {
                let day = |text: Option<String>| parse_day(&text.context("--from, --split and --to are required")?);
                run_screen(&hub, &store, &coins, (day(from)?, day(split)?, day(to)?), &out)?;
                return Ok(());
            };
            std::fs::create_dir_all(&out)?;
            loop {
                // Days that ended two hours ago: late receipts are published and the day can be cached.
                let to = floor_to(now_ns() - 2 * HOUR, DAY);
                // A run takes a while at the fleet's CPU share; it is stuck only after half a day.
                let mut status = Status { heartbeat_ns: now_ns(), max_silence_seconds: 12 * 3600, ..Status::default() };
                write_atomic(&out.join("status.json"), &serde_json::to_string_pretty(&status)?)?;
                match run_screen(&hub, &store, &coins, (to - days * DAY, to - holdout * DAY, to), &out) {
                    Ok((0, failed)) => status.problems.push(format!("no market could be screened ({failed} failed)")),
                    Ok((markets, failed)) => status.notes.push(format!("{markets} markets screened through {}, {failed} failed (errors.json)", &format_iso(to - DAY)[..10])),
                    Err(error) => status.problems.push(format!("screen failed: {error:#}")),
                }
                if let (Some(target), Some(source)) = (&preserve, roots.first()) {
                    match avmm::store::preserve::preserve(source, target, &preserve_coins, now_ns() - 3 * HOUR) {
                        Ok((files, bytes)) => status.notes.push(format!("preserved {files} new files ({} MB) of {}", bytes / 1_000_000, preserve_coins.join(", "))),
                        Err(error) => status.problems.push(format!("preserve failed: {error:#}")),
                    }
                }
                (status.heartbeat_ns, status.max_silence_seconds) = (now_ns(), (hours * 3600.0) as i64 + 12 * 3600);
                write_atomic(&out.join("status.json"), &serde_json::to_string_pretty(&status)?)?;
                eprintln!("{} {}", format_iso(now_ns()), status.problems.iter().chain(&status.notes).cloned().collect::<Vec<_>>().join("; "));
                std::thread::sleep(std::time::Duration::from_secs_f64(hours * 3600.0));
            }
        }
        Command::Follow { dir, coins, from, shorts, spec, until, max_lag_minutes, jobs } => {
            rayon::ThreadPoolBuilder::new().num_threads(jobs.unwrap_or(0)).build_global()?;
            let spec = match (spec, coins.is_empty(), from) {
                (Some(path), ..) => Some(serde_json::from_str(&std::fs::read_to_string(&path).with_context(|| path.display().to_string())?)?),
                (None, false, Some(from)) => Some(Spec::default_grid(coins, &from, shorts)),
                _ => None,
            };
            let until = until.map(|day| parse_day(&day)).transpose()?;
            let (mut grid, store) = (Grid::open(&dir, spec)?, ObsStore::new(cli.obs));
            std::fs::create_dir_all(dir.join("report"))?;
            // The first step reads a day of archive per coin: minutes at the fleet's CPU share.
            let starting = report::Status { heartbeat_ns: now_ns(), max_silence_seconds: 3600, notes: vec!["starting: reading the last day of the archive".into()], ..Default::default() };
            write_atomic(&dir.join("status.json"), &serde_json::to_string_pretty(&starting)?)?;
            loop {
                let (now, clock) = (now_ns(), std::time::Instant::now());
                let before: Vec<i64> = grid.coins.iter().map(|run| run.state.cursor_ns).collect();
                let cursors: std::collections::HashMap<String, i64> = grid.coins.iter().map(|run| (run.state.coin.clone(), run.state.cursor_ns)).collect();
                let failures = grid.step(&hub, &store, |coin| {
                    let (target, published) = live_target(&hub, coin, now)?;
                    // A follower far behind advances an hour a step, so the heartbeat keeps
                    // coming while it catches up; a backtest takes whole days.
                    Ok((until.map_or(target.min(cursors[coin] + HOUR), |until| target.min(until)), published))
                })?;
                let advanced: Vec<i64> = grid.coins.iter().zip(&before).map(|(run, before)| run.state.cursor_ns - before).collect();
                let states = grid.states();
                let status = report::grid_status(&states, now_ns(), &failures, &advanced, max_lag_minutes * MINUTE);
                let text = report::text(&grid.spec, &states, &status, now_ns());
                write_atomic(&dir.join("status.json"), &serde_json::to_string_pretty(&status)?)?;
                write_atomic(&dir.join("report/index.html"), &report::html(&text))?;
                write_atomic(&dir.join("report/summary.csv"), &report::csv(&grid.spec, &states))?;
                let gained = advanced.iter().copied().max().unwrap_or(0);
                if gained >= 10 * MINUTE || !status.problems.is_empty() {
                    eprintln!("{} through {} (+{} min of market time in {:.1?}){}", format_iso(now), format_iso(grid.cursor()), gained / MINUTE, clock.elapsed(),
                              status.problems.iter().map(|p| format!("\n  ! {p}")).collect::<String>());
                }
                if until.is_some_and(|until| grid.cursor() >= until) {
                    print!("{text}");
                    break;
                }
                if gained < 10 * MINUTE {
                    std::thread::sleep(std::time::Duration::from_secs(20)); // caught up: the hub publishes about once a minute
                }
            }
        }
        Command::Report { dir } => {
            let (spec, states) = grid::read(&dir)?;
            print!("{}", report::text(&spec, &states, &read_status(&dir).unwrap_or_default(), now_ns()));
        }
        Command::Health { dir } => {
            let problems = read_status(&dir).map_or_else(|error| vec![format!("{error:#}")], |status| status.problems_at(now_ns()));
            if !problems.is_empty() {
                eprintln!("{}", problems.join("\n"));
                std::process::exit(1);
            }
            println!("ok");
        }
    }
    Ok(())
}
