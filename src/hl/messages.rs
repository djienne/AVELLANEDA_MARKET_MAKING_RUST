//! Native Hyperliquid public frames.
//!
//! The same structs parse hub Parquet payloads and hub WebSocket frames: unknown keys
//! (`channel`, `coin`, the hub's `_hub` reference) are ignored. Prices and sizes arrive
//! as decimal strings and are parsed with correct rounding, as Python's `float()` does.
use serde::{Deserialize, Deserializer};

fn num<'de, D: Deserializer<'de>>(d: D) -> Result<f64, D::Error> {
    let text: &str = Deserialize::deserialize(d)?;
    text.parse().map_err(serde::de::Error::custom)
}

fn opt_num<'de, D: Deserializer<'de>>(d: D) -> Result<Option<f64>, D::Error> {
    let text: Option<&str> = Deserialize::deserialize(d)?;
    text.map(|t| t.parse().map_err(serde::de::Error::custom)).transpose()
}

/// `{"channel": ..., "data": T}`
#[derive(Deserialize)]
pub struct Frame<T> {
    pub data: T,
}

#[derive(Deserialize, Clone, Copy, Debug)]
pub struct Level {
    #[serde(deserialize_with = "num")]
    pub px: f64,
    #[serde(deserialize_with = "num")]
    pub sz: f64,
}

/// `l2Book`: `levels[0]` bids (best first), `levels[1]` asks (best first).
#[derive(Deserialize)]
pub struct L2Book {
    pub time: i64,
    pub levels: [Vec<Level>; 2],
}

/// `trades`: `side` is the aggressor, `B` buy or `A` sell.
#[derive(Deserialize)]
pub struct Trade {
    pub side: char,
    #[serde(deserialize_with = "num")]
    pub px: f64,
    #[serde(deserialize_with = "num")]
    pub sz: f64,
    pub time: i64,
    pub tid: u64,
}

/// `activeAssetCtx`: perp context. Spot contexts lack `funding` and `oraclePx`.
#[derive(Deserialize)]
pub struct AssetCtx {
    pub ctx: Ctx,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Ctx {
    #[serde(default, deserialize_with = "opt_num")]
    pub funding: Option<f64>,
    #[serde(deserialize_with = "num")]
    pub mark_px: f64,
    #[serde(default, deserialize_with = "opt_num")]
    pub oracle_px: Option<f64>,
}

/// Settled hourly funding (hub `funding` stream, from `fundingHistory`).
#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Funding {
    #[serde(deserialize_with = "num")]
    pub funding_rate: f64,
    pub time: i64,
}
