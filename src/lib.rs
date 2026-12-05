//! Avellaneda–Stoikov research market maker for Hyperliquid perps.
//!
//! Modules follow the science: venue rules (`hl`), hub data (`data`), calibration
//! (`calib`), the quote model (`model`) and the paper exchange (`sim`).
pub mod calib;
pub mod data;
pub mod hl;
pub mod model;
pub mod run;
pub mod sim;
pub mod store;
pub mod time;
