use clap::{Parser, Subcommand};

/// Avellaneda–Stoikov research market maker for Hyperliquid perps (paper only).
#[derive(Parser)]
#[command(version, about)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Print the tick size and rounded bid/ask for a price.
    Tick { price: f64, sz_decimals: u32 },
}

fn main() -> anyhow::Result<()> {
    match Cli::parse().command {
        Command::Tick { price, sz_decimals } => {
            let tick = avmm::hl::rules::tick_size(price, sz_decimals)?;
            let bid = avmm::hl::rules::round_price(price, sz_decimals, true)?;
            let ask = avmm::hl::rules::round_price(price, sz_decimals, false)?;
            println!("tick={tick} bid={bid} ask={ask}");
        }
    }
    Ok(())
}
