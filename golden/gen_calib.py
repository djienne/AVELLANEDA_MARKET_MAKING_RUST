"""Golden calibration cases from the Python reference estimator (scripts/).

Run: docker compose -f compose.research.yml run --rm golden /golden/gen_calib.py MNT 2026-12-02T12:00:00+00:00 ...
Each case keeps estimate()'s full output plus the windows and 5-s grid it was fitted on.
"""
import json
import math
import sys

import pandas as pd

from calculate_avellaneda_parameters import estimate
from intensity import window_depths
from utils import load_book_data, load_trades_data, mid_grid, stream_path

ROOT = "/freqtrade/central-data"
coin, cases = sys.argv[1], []
for asof in sys.argv[2:]:
    p = estimate(coin, ROOT, asof, bootstrap=0)
    cutoff = pd.Timestamp(asof)
    book = load_book_data(stream_path(ROOT, coin, "orderbooks"), cutoff - pd.Timedelta(hours=24), cutoff, depth=1)
    data_start, data_end = max(cutoff - pd.Timedelta(hours=24), book.index.min()), book.index.max()
    trades = load_trades_data(stream_path(ROOT, coin, "trades"), data_start, cutoff)
    w = window_depths(book, trades, data_start, data_end, p["quantity"])
    mid5 = mid_grid(book, data_start.ceil("5s"), data_end.floor("5s"))
    moves = w.move.dropna()
    cases.append({"asof": asof, "params": p, "windows": {
        "rows": len(w), "coverage": w.attrs["coverage"], "moves": len(moves),
        "sums": [math.fsum(w[c]) for c in ("mid", "bid_depth", "ask_depth")] + [math.fsum(moves)],
        "depths": {"bid": w.bid_depth.tolist(), "ask": w.ask_depth.tolist()},
        "sample": [[int(t.value), r.mid, r.bid_depth, r.ask_depth, None if pd.isna(r.move) else r.move]
                   for t, r in list(w.iterrows())[::97]]},
        "mid5": {"rows": len(mid5), "valid": int(mid5.notna().sum()), "sum": math.fsum(mid5.dropna())}})
    print(asof, p["data_valid"], p.get("reasons"), len(w), flush=True)
with open(f"/golden/fixtures/calib_{coin}.json", "w") as handle:
    json.dump(cases, handle)
