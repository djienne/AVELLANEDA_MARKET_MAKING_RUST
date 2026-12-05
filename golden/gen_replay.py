"""Golden ledgers from the Python reference replay (scripts/backtest.py), gap-aware as the hub
studies ran it: causal refits every 15 minutes, published 15 s later, one replay per cell.

Run: docker compose -f compose.research.yml run --rm golden /golden/gen_replay.py MNT 2026-12-02T00:00:00+00:00 24
The schedule Python replayed is saved with the ledgers, so the Rust engine is fed the same
parameters (its own fit differs from L-BFGS-B's by up to 4e-4 in k, enough to move a quote).
Cells without the markout term and the fixed quote are included because the markout-aware
default mostly abstains: a parity of empty ledgers would prove nothing.
"""
import copy
import json
import sys
from functools import partial

import pandas as pd

from backtest import prepare_replay_events, replay
from calculate_avellaneda_parameters import estimate
from evaluate import fixed_quote
from quote_model import quote_decision
from utils import load_book_data, load_funding_data, load_trades_data, safe_read_parquet, stream_path

ROOT, EXTEND_SECONDS = "/freqtrade/central-data", 5400
coin, start, hours = sys.argv[1], pd.Timestamp(sys.argv[2]), float(sys.argv[3])
finish, prior = start + pd.Timedelta(hours=hours), start - pd.Timedelta(hours=24)


def grid_policy(gamma, horizon, p, book, now, q, remaining, markout=True):
    """joint_grid_hub.grid_policy."""
    if not markout:
        p = dict(p, intensity={s: dict(m, markout=dict(m["markout"], value=[0.] * len(m["markout"]["value"])))
                               for s, m in p["intensity"].items()})
    return quote_decision(dict(p, gamma_usdc=gamma), book, now, q, remaining, planning_seconds=horizon * 60)


observed = {"book": load_book_data(stream_path(ROOT, coin, "orderbooks"), prior, finish),
            "trades": load_trades_data(stream_path(ROOT, coin, "trades"), prior, finish),
            "contexts": safe_read_parquet(stream_path(ROOT, coin, "contexts"), prior, finish)}
try:
    funding = load_funding_data(stream_path(ROOT, coin, "funding"), start, finish)
except ValueError:
    funding = pd.DataFrame()
schedule, saved, published = [], [], []
for cutoff in pd.date_range(start, finish, freq="15min", inclusive="left"):
    try:
        p = estimate(coin, ROOT, cutoff, bootstrap=0, observations=observed, gap_aware=True)
        slim = copy.deepcopy(p)
        slim["volatility"]["cumulative_log_variance"] = []  # rebuilt from ewma_variance_per_sample
        for model in slim["intensity"].values():
            model["calibration"] = {"delta": [], "observed": [], "predicted": []}
        if p["data_valid"]:
            curve = p["volatility"]["cumulative_log_variance"]
            step = curve[-1] - curve[-2]
            p["volatility"]["cumulative_log_variance"] = curve + [
                curve[-1] + step * (i + 1) for i in range(EXTEND_SECONDS // 5 + 1 - len(curve))]
    except Exception as exc:
        p, slim = {"pair": f"{coin}/USDC:USDC", "data_valid": False, "trade_enabled": False, "reasons": [str(exc)]}, None
    p["timestamp"] = (cutoff + pd.Timedelta(seconds=15)).isoformat()
    if slim is not None:
        slim["timestamp"] = p["timestamp"]
    schedule.append(p)
    saved.append(slim)
    published.append(p["timestamp"])
print(coin, "estimates:", len(schedule), "valid:", sum(p["data_valid"] for p in schedule), flush=True)

prepared = prepare_replay_events(observed["book"], observed["trades"], schedule, start, finish, funding, gap_aware=True)
no_markout = partial(grid_policy, 2., 30, markout=False)
cells = [("default", 1., quote_decision, True), ("no_markout", 1., no_markout, True), ("no_markout", 10., no_markout, True),
         ("control", 1., no_markout, False), ("fixed", 1., fixed_quote, True), ("fixed", 10., fixed_quote, True),
         ("g10_h60", 1., partial(grid_policy, 10., 60, markout=False), True)]
out = []
for name, latency, policy, post_only in cells:
    r = replay(observed["book"], observed["trades"], schedule, start, finish, funding=funding, latency=latency,
               policy=policy, prepared_events=prepared, gap_aware=True, post_only=post_only)
    for fill in r["fills"]:
        for key in [k for k in fill if k.startswith("markout_")]:
            del fill[key]
    out.append({"name": name, "latency": latency, "post_only": post_only,
                "result": {k: r[k] for k in ("fills", "cycles", "net_pnl", "fees", "funding_paid", "round_trips", "errors",
                                             "max_drawdown", "observable_pnl", "gap_affected_round_trips", "trial_state")}})
    print(f"  {name:10s} {latency:4.0f}s fills {len(r['fills']):4d} trips {r['round_trips']:3d} net {r['net_pnl']} "
          f"gap-affected {r['gap_affected_round_trips']} errors {r['errors']}", flush=True)
with open(f"/golden/fixtures/replay_{coin}.json", "w") as handle:
    json.dump({"coin": coin, "start": start.isoformat(), "end": finish.isoformat(), "published": published,
               "schedule": saved, "cells": out}, handle)
