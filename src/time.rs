//! UTC time as integer nanoseconds since the epoch, with RFC 3339 text at the edges.
use anyhow::{Context, Result};
use chrono::{DateTime, NaiveDate, SecondsFormat, Utc};

pub const SECOND: i64 = 1_000_000_000;
pub const MINUTE: i64 = 60 * SECOND;
pub const HOUR: i64 = 60 * MINUTE;
pub const DAY: i64 = 24 * HOUR;

pub fn now_ns() -> i64 {
    Utc::now().timestamp_nanos_opt().expect("clock within range")
}

pub fn floor_to(t_ns: i64, step_ns: i64) -> i64 {
    t_ns.div_euclid(step_ns) * step_ns
}

pub fn ceil_to(t_ns: i64, step_ns: i64) -> i64 {
    floor_to(t_ns + step_ns - 1, step_ns)
}

/// A timezone-aware RFC 3339 timestamp, as Python's `isoformat()` writes it.
pub fn parse_iso(text: &str) -> Result<i64> {
    DateTime::parse_from_rfc3339(text).with_context(|| format!("timestamp {text}"))?
        .timestamp_nanos_opt().context("timestamp out of range")
}

/// UTC midnight of a `YYYY-MM-DD` date.
pub fn parse_day(text: &str) -> Result<i64> {
    let date = NaiveDate::parse_from_str(text, "%Y-%m-%d").with_context(|| format!("date {text}"))?;
    date.and_hms_opt(0, 0, 0).context("midnight")?.and_utc().timestamp_nanos_opt().context("date out of range")
}

pub fn format_iso(t_ns: i64) -> String {
    DateTime::<Utc>::from_timestamp_nanos(t_ns).to_rfc3339_opts(SecondsFormat::AutoSi, false)
}

/// The UTC day of an instant, `YYYY-MM-DD`.
pub fn format_day(t_ns: i64) -> String {
    format_iso(t_ns)[..10].to_string()
}

/// serde adapter: nanoseconds in memory, RFC 3339 in JSON.
pub mod iso {
    use serde::{Deserialize, Deserializer, Serializer};

    pub fn serialize<S: Serializer>(t_ns: &i64, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.serialize_str(&super::format_iso(*t_ns))
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(deserializer: D) -> Result<i64, D::Error> {
        let text = String::deserialize(deserializer)?;
        super::parse_iso(&text).map_err(serde::de::Error::custom)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn iso_round_trip_and_rounding() {
        let t = parse_iso("2026-12-02T11:59:59.907000+00:00").unwrap();
        assert_eq!(t, 1_796_212_799_907_000_000);
        assert_eq!(parse_iso("2026-12-02T11:59:59.907Z").unwrap(), t);
        assert_eq!(parse_iso(&format_iso(t)).unwrap(), t);
        assert_eq!((floor_to(t, 5 * SECOND), ceil_to(t, 5 * SECOND)), (1_796_212_795 * SECOND, 1_796_212_800 * SECOND));
        assert_eq!(ceil_to(10 * SECOND, 5 * SECOND), 10 * SECOND);
    }
}
