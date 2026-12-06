//! Durable outputs: columnar tables for large data, atomic files for small state.
pub mod journal;
pub mod obs;
pub mod parquet;
pub mod preserve;
