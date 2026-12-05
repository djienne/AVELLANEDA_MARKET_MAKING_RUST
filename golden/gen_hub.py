"""Golden summary of one hub day from the Python reference reader (hub/hl_reader.py).

Run: docker compose -f compose.research.yml run --rm golden /golden/gen_hub.py MNT 2026-12-02
"""
import json
import math
import sys
from datetime import datetime, timezone

from hl_reader import STREAMS, events, load, project

ROOT = "/freqtrade/central-data"
coin, day = sys.argv[1], sys.argv[2]
start = int(datetime.fromisoformat(day).replace(tzinfo=timezone.utc).timestamp() * 1000)
end = start + 86_400_000 - 1
out = {"coin": coin, "start_ms": start, "end_ms": end}


def samples(kind, every):
    """Exact rows, including the nanosecond receipt clock that load() rounds to float seconds."""
    rows = list(events(ROOT, coin, STREAMS[kind], start, end))
    return [{"received_ns": row["received_ns"], "exchange_ms": row["exchange_ms"],
             "rows": list(project(row, kind, 5))} for row in rows[::every]]


books = load(ROOT, coin, "orderbooks", start, end)
out["books"] = {
    "rows": len(books),
    "levels": sum(b[f"{s}_price_{i}"] is not None for b in books for s in ("bid", "ask") for i in range(20)),
    "sums": [math.fsum(b[k] for b in books) for k in ("bid_price_0", "ask_price_0", "bid_size_0", "ask_size_0")],
    "samples": samples("orderbooks", 5000)}
trades = load(ROOT, coin, "trades", start, end)
out["trades"] = {
    "rows": len(trades), "buys": sum(t["side"] == "buy" for t in trades),
    "sums": [math.fsum(t["price"] * t["size"] for t in trades), math.fsum(t["size"] for t in trades),
             math.fsum(t["exchange_timestamp"] for t in trades)],
    "samples": samples("trades", 100)}
contexts = load(ROOT, coin, "contexts", start, end)
out["contexts"] = {"rows": len(contexts),
                   "sums": [math.fsum(c["funding_rate"] for c in contexts), math.fsum(c["mark_price"] for c in contexts),
                            math.fsum(c["oracle_price"] for c in contexts)]}
funding = load(ROOT, coin, "funding", start, end)
out["funding"] = [[f["exchange_timestamp"], f["funding_rate"]] for f in funding]
path = f"/golden/fixtures/hub_{coin}_{day.replace('-', '')}.json"
with open(path, "w") as handle:
    json.dump(out, handle)
print(path, {k: (v["rows"] if isinstance(v, dict) else len(v)) for k, v in out.items() if k in ("books", "trades", "contexts", "funding")})
