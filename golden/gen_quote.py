"""Golden quote_decision cases from the Python reference policy (scripts/quote_model.py).

Run: docker compose -f compose.research.yml run --rm golden /golden/gen_quote.py
Parameters are the Python estimates saved in calib_<coin>.json; books are real 5-level hub
snapshots from the 30 minutes those parameters were valid. Real markout-aware parameters mostly
wait, so the variants also strip or invert the markout, change fees, risk, horizon, funding,
inventory and remaining holding time. The action mix is printed and asserted by the Rust test.
"""
import collections
import copy
import json

import numpy as np
import pandas as pd

from quote_model import quote_decision
from utils import load_book_data, stream_path

ROOT, EXTEND_SECONDS = "/freqtrade/central-data", 5400

VARIANTS = [
    {},
    {"markout": "zero"},
    {"markout": "zero", "maker_fee": 0.0},
    {"markout": "plus"},
    {"markout": "plus", "gamma": 50.0},
    {"quantity": "target"},
    {"quantity": "target", "markout": "zero"},
    {"quantity": "target", "markout": "zero", "remaining": 900.0},
    {"quantity": "target", "markout": "zero", "remaining": 40.0},
    {"quantity": "target", "remaining": 0.0},
    {"quantity": "target", "markout": "zero", "remaining": -5.0},
    {"quantity": "partial", "markout": "zero", "remaining": 600.0},
    {"quantity": "partial", "markout": "plus"},
    {"markout": "zero", "gamma": 0.1, "planning": 300},
    {"markout": "zero", "gamma": 10.0, "planning": 900},
    {"markout": "zero", "gamma": 1e3, "planning": 2700},
    {"markout": "zero", "gamma": 1e5, "planning": 3600},
    {"quantity": "target", "markout": "zero", "gamma": 1e4, "planning": 3600, "funding": 2e-4},
    {"quantity": "target", "markout": "zero", "gamma": 1e3, "planning": 3600, "funding": -2e-4},
    {"quantity": "target", "markout": "plus", "gamma": 1e5},
    {"markout": "zero", "funding": 5e-4, "planning": 3600},
    {"markout": "zero", "stake": 20.0},
    {"stake": 5.0},
]


def extend_forecast(curve):
    """joint_grid_hub.extend_forecast: 30 more minutes at the final 5-s increment."""
    step = curve[-1] - curve[-2]
    return curve + [curve[-1] + step * (i + 1) for i in range(EXTEND_SECONDS // 5 + 1 - len(curve))]


def levels(row, side):
    out = []
    for i in range(20):
        price, size = row.get(f"{side}_price_{i}"), row.get(f"{side}_size_{i}")
        if price is None or not np.isfinite(price) or not np.isfinite(size):
            break
        out.append([float(price), float(size)])
    return out


books, cases, mix = [], [], collections.Counter()
for coin in ("MNT", "PAXG"):
    for index, fixture in enumerate(json.load(open(f"/golden/fixtures/calib_{coin}.json"))):
        base = fixture["params"]
        asof = pd.Timestamp(base["timestamp"])
        frame = load_book_data(stream_path(ROOT, coin, "orderbooks"), asof, asof + pd.Timedelta(minutes=29, seconds=50))
        frame = frame[frame.clock_valid]
        # Evenly spread, plus the snapshots just before and after the 15-min re-entry boundary.
        edge = int(frame.index.searchsorted(asof + pd.Timedelta(minutes=15)))
        chosen = sorted({min(max(int(i), 0), len(frame) - 1)
                         for i in [*np.linspace(0, len(frame) - 1, 22), edge - 2, edge - 1, edge, edge + 1]})
        unit = 10.0 ** -base["market"]["sz_decimals"]
        for position in chosen:
            row, at = frame.iloc[position], frame.index[position]
            snapshot = {"timestamp": at.timestamp() * 1000, "received_at": row.received_at.timestamp(),
                        "bids": levels(row, "bid"), "asks": levels(row, "ask")}
            books.append({"event_ms": int(at.value // 10**6), "received_ns": int(row.received_at.value),
                          "bids": snapshot["bids"], "asks": snapshot["asks"]})
            ready = -(-max(at.value, row.received_at.value) // 10**6) * 10**6  # next whole millisecond
            for number, variant in enumerate(VARIANTS):
                # Mostly a fresh book; every 7th case is stale (+2.5 s) or ahead of the clock (-1.5 s).
                shift = [0, 700, 1900, 0, 300, 2500, 0, -1500][(position + number) % 8]
                now = pd.Timestamp(ready + shift * 10**6, tz="UTC")
                p = copy.deepcopy(base)
                p["volatility"]["cumulative_log_variance"] = extend_forecast(p["volatility"]["cumulative_log_variance"])
                p["gamma_usdc"] = variant.get("gamma", p["gamma_usdc"])
                if "maker_fee" in variant:
                    p["market"]["maker_fee"] = variant["maker_fee"]
                if "funding" in variant:
                    p["funding_rate"] = variant["funding"]
                for model in p["intensity"].values():
                    if variant.get("markout") == "zero":
                        model["markout"]["value"] = [0.0] * len(model["markout"]["value"])
                    elif variant.get("markout") == "plus":  # deeper fills gain more: interior optima
                        model["markout"]["value"] = [0.5 * d for d in model["markout"]["delta"]]
                stake = variant.get("stake", 50.0)
                target = round(min(np.floor(stake / snapshot["bids"][0][0] / unit + 1e-9) * unit, p["quantity"]),
                               p["market"]["sz_decimals"])
                quantity = {"target": target, "partial": round(max(unit, 0.4 * target), p["market"]["sz_decimals"])}.get(
                    variant.get("quantity"), 0.0)
                remaining, planning = variant.get("remaining", 1800.0), variant.get("planning", 1800)
                try:
                    out = quote_decision(p, snapshot, now, quantity, remaining, stake, planning)
                    mix[out["action"] + ("" if out["reason"] == "model" else ":" + out["reason"])] += 1
                except ValueError as exc:
                    out = {"error": str(exc)}
                    mix["error: " + str(exc)] += 1
                cases.append({"coin": coin, "set": index, "book": len(books) - 1, "now_ns": int(now.value),
                              "quantity": quantity, "remaining": remaining, "stake": stake, "planning": planning,
                              "gamma": p["gamma_usdc"], "markout": variant.get("markout", "as_is"),
                              "maker_fee": variant.get("maker_fee"), "funding": variant.get("funding"), "out": out})
print(len(books), "books,", len(cases), "cases")
for key, count in sorted(mix.items()):
    print(f"  {key}: {count}")
with open("/golden/fixtures/quote.json", "w") as handle:
    json.dump({"books": books, "cases": cases}, handle)
