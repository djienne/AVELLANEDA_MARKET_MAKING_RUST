"""Golden tick/rounding cases from the Python reference (scripts/utils.py).

Run: docker compose -f compose.research.yml run --rm golden /golden/gen_rules.py
"""
import json
import math

import numpy as np

from utils import get_tick_size, round_price

rng = np.random.default_rng(20261205)
prices = list(10 ** rng.uniform(-6, 6, 1000))
for e in range(-6, 7):  # powers of ten and their neighbours stress log10/floor
    p = 10.0 ** e
    prices += [p, math.nextafter(p, 0), math.nextafter(p, math.inf), p * 0.99999, p * 1.00001]
cases = []
for i, p in enumerate(prices):
    for szd in range(6):
        try:
            tick = get_tick_size(float(p), szd)
        except ValueError:
            continue
        cases.append({"price": float(p), "sz_decimals": szd, "tick": tick,
                      "bid": round_price(float(p), szd, True), "ask": round_price(float(p), szd, False)})
with open("/golden/fixtures/rules.json", "w") as handle:
    json.dump(cases, handle)
print(f"{len(cases)} cases")
