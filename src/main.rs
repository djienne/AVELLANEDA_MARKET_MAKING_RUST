use std::path::PathBuf;

use anyhow::{Context, Result};
use avmm::calib::params::estimate_hub;
use avmm::data::hub::Hub;
use avmm::run::screen::{screen, summary, MarketScreen};
use avmm::store::obs::ObsStore;
use avmm::time::{now_ns, parse_day, parse_iso, DAY};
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
    }
    Ok(())
}
