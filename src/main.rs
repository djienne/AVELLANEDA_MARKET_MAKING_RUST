use std::path::PathBuf;

use anyhow::{Context, Result};
use avmm::calib::params::estimate_hub;
use avmm::data::hub::Hub;
use avmm::run::grid::{live_target, write_atomic, Grid, Spec};
use avmm::run::report::{self, Status};
use avmm::run::screen::{screen, summary, MarketScreen};
use avmm::store::obs::ObsStore;
use avmm::time::{format_iso, now_ns, parse_day, parse_iso, DAY, MINUTE};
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
    /// Rank perps by fee-net maker fill value on historical days.
    Screen {
        /// First day, YYYY-MM-DD.
        #[arg(long)]
        from: String,
        /// First holdout day.
        #[arg(long)]
        split: String,
        /// Day after the last day.
        #[arg(long)]
        to: String,
        /// Subset of coins; default every perp in the archive.
        #[arg(long, value_delimiter = ',')]
        coins: Vec<String>,
        #[arg(long, default_value = "runtime/screen")]
        out: PathBuf,
        /// Parallel readers of the hub mount.
        #[arg(long, default_value_t = 8)]
        jobs: usize,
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

fn read_status(dir: &std::path::Path) -> Result<Status> {
    let path = dir.join("status.json");
    serde_json::from_str(&std::fs::read_to_string(&path).with_context(|| path.display().to_string())?).context("status.json")
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    let hub = Hub::new(cli.hub);
    match cli.command {
        Command::Calibrate { coin, asof, stake } => {
            let asof = asof.map_or(Ok(now_ns()), |text| parse_iso(&text))?;
            println!("{}", serde_json::to_string_pretty(&estimate_hub(&hub, &coin, asof, stake)?)?);
        }
        Command::Screen { from, split, to, coins, out, jobs } => {
            rayon::ThreadPoolBuilder::new().num_threads(jobs).build_global()?;
            let (from, split, to) = (parse_day(&from)?, parse_day(&split)?, parse_day(&to)?);
            let days: Vec<i64> = (0..(to - from) / DAY).map(|i| from + i * DAY).collect();
            let coins = if coins.is_empty() { hub.perps()? } else { coins };
            let store = ObsStore::new(cli.obs);
            let results: Vec<(String, Result<MarketScreen>)> = coins.par_iter().map(|coin| {
                let result = screen(&store, &hub, coin, &days, split);
                eprintln!("{coin}: {}", result.as_ref().map_or_else(|e| format!("error: {e:#}"), |r| format!("{} windows, {} days skipped", r.windows, r.skipped.len())));
                (coin.clone(), result)
            }).collect();
            let markets: Vec<&MarketScreen> = results.iter().filter_map(|(_, r)| r.as_ref().ok()).collect();
            let errors: Vec<(&String, String)> = results.iter().filter_map(|(c, r)| Some((c, format!("{:#}", r.as_ref().err()?)))).collect();
            let text = format!("{}\n{} markets screened, {} errors\n", summary(&markets), markets.len(), errors.len());
            std::fs::create_dir_all(&out)?;
            let save = |name: &str, value: String| std::fs::write(out.join(name), value).with_context(|| name.to_string());
            save("markets.json", serde_json::to_string(&markets)?)?;
            save("errors.json", serde_json::to_string_pretty(&errors)?)?;
            save("summary.txt", text.clone())?;
            print!("{text}");
        }
        Command::Follow { dir, coins, from, spec, until, max_lag_minutes, jobs } => {
            rayon::ThreadPoolBuilder::new().num_threads(jobs.unwrap_or(0)).build_global()?;
            let spec = match (spec, coins.is_empty(), from) {
                (Some(path), ..) => Some(serde_json::from_str(&std::fs::read_to_string(&path).with_context(|| path.display().to_string())?)?),
                (None, false, Some(from)) => Some(Spec::default_grid(coins, &from)),
                _ => None,
            };
            let until = until.map(|day| parse_day(&day)).transpose()?;
            let (mut grid, store) = (Grid::open(&dir, spec)?, ObsStore::new(cli.obs));
            std::fs::create_dir_all(dir.join("report"))?;
            loop {
                let (now, clock) = (now_ns(), std::time::Instant::now());
                let before: Vec<i64> = grid.coins.iter().map(|run| run.state.cursor_ns).collect();
                let failures = grid.step(&hub, &store, |coin| {
                    let (target, published) = live_target(&hub, coin, now)?;
                    Ok((until.map_or(target, |until| target.min(until)), published))
                })?;
                let advanced: Vec<i64> = grid.coins.iter().zip(&before).map(|(run, before)| run.state.cursor_ns - before).collect();
                let status = report::grid_status(&grid, now_ns(), &failures, &advanced, max_lag_minutes * MINUTE);
                let text = report::text(&grid, &status, now_ns());
                write_atomic(&dir.join("status.json"), &serde_json::to_string_pretty(&status)?)?;
                write_atomic(&dir.join("report/index.html"), &report::html(&text))?;
                write_atomic(&dir.join("report/summary.csv"), &report::csv(&grid))?;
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
            let grid = Grid::open(&dir, None)?;
            print!("{}", report::text(&grid, &read_status(&dir).unwrap_or_default(), now_ns()));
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
