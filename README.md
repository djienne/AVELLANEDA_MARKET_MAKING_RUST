# Avellaneda–Stoikov market maker for Hyperliquid perps, in Rust (paper only)

A screener, a backtest and a dry-run grid for the constrained flat/long Avellaneda–Stoikov
policy of the sibling Python project (`../AVELLANEDA_MARKET_MAKING_FREQTRADE`).

It holds no keys, sends no orders and opens no exchange connection. Its only input is the
public-data archive written by `../HYPERLIQUID_DATA` (mounted read-only). It never goes
live by itself: it produces evidence for a person to decide on.

| | |
|---|---|
| Folder | `AVELLANEDA_MARKET_MAKING_RUST` |
| Compose project | `avellaneda-rust` (`docker-compose.yml`) |
| Containers | `avmm_grid` (dry-run grid), `avmm_screen` (daily re-screen) |
| Image | `avellaneda_market_making_rust:local`, built from `Dockerfile` |
| Binary | `avmm` (`calibrate`, `screen`, `follow`, `report`, `health`) |
| Ports | none; the report is a file, `runtime/grid/report/index.html` |

## What runs

**`avmm_grid`** advances simulated accounts through the hub archive, about three minutes
behind the market (it reads only what the hub has certainly finished publishing, and
waits 30 s more for stragglers), and resumes from its checkpoint after a restart. An account is one
parameter cell under one execution scenario on one coin, with 50 USDC.

- Cells vary one thing around the reference policy (gamma 2, 30-min planning horizon,
  15-s markout, 15-min re-entry lock, cancel/replace every 15 s): the risk ratio rho
  (0.1, 1, 10), the planning horizon (10, 60 min), the markout horizon (60, 300 s, none),
  no re-entry lock, and keeping an unchanged quote.
- Scenarios cross an execution assumption with a latency measured on real orders (Tokyo,
  this PC). They are not hypotheses: they show how much of a result is the assumption.
  Neighbours differ by one thing:
  - `pessimistic`: back of the queue, and hit whenever the book comes through the order;
  - `central`: PowerProb(2) queue, filled by prints only (the Python replay's rule);
  - `optimistic`: front of the queue, prints only.
- A cell is judged under the pessimistic queue at this PC's latency, on complete UTC days.
  Every account is liquidated at 00:00 UTC, so days are separate observations.
- Only days since the grid was created can make a `candidate`, and the bound they must
  clear allows for all coin x cell lines being tried at once (see the report's footer).
- rho is the model's risk penalty over the horizon in units of one maker fee. Gamma for a
  rho cell is fixed per coin and day from the median realized volatility of the seven
  days before, so the same rho means the same thing on a quiet and on a wild coin.
- Parameters (A, k, markout, volatility) are refitted every 15 minutes from the previous
  24 hours and used 15 s after their cutoff.

**`avmm_screen`** runs once a day: it ranks every perp in the archive by the fee-net value
of a maker fill at fixed distances (selection days, then a holdout it never chose on),
caches each coin's new day of observations (`runtime/obs`, which outlives the hub's
90-day retention), and mirrors the grid coins' raw archive hours into `preserved/`.

## Start, stop, look

```bash
docker compose build            # also runs the unit checks
docker compose up -d
docker compose ps               # both services report healthy / unhealthy
docker compose exec avmm-grid avmm report --dir /data/grid
docker compose logs -f avmm-grid
```

Health is more than liveness: `avmm health` fails when the heartbeat stops, when a coin
falls behind the hub without catching up, or when a coin cannot be read. The same block
heads the report page. A grid far behind (first start, or after the fleet was stopped) is
healthy while it is catching up: it first reads the last day of the archive, then
advances an hour of market time per step. A market day costs about 200 CPU-seconds, so
at the fleet's CPU share (0.1 core) a missed day takes about half an hour.

The services run as root inside their containers: `./runtime` is shared with the research
container, and on this Windows bind mount one user cannot write what another created.

The grid's coins and start day are fixed when it is created. To change them, give `--dir`
a new directory; a grid refuses another specification, and a second process on the same
directory.

## Where things are

```
runtime/grid/spec.json            cells, scenarios, coins, start day, creation day
runtime/grid/state.json           checkpoint: market state and every account
runtime/grid/status.json          health
runtime/grid/report/index.html    the report (reloads itself); summary.csv has every account
runtime/grid/journal/<table>/<day>.jsonl          the open day, fsynced before each checkpoint
runtime/grid/tables/<table>/date=<day>.parquet    closed days
runtime/screen/latest/            summary.txt, markets.json, errors.json, status.json
runtime/obs/                      per coin-day: one-second mids and trades (Parquet)
preserved/events/...              archive hours of the grid coins, hub layout
```

Tables: `fills`, `cycles` (round trips), `equity` (every 15 min per account),
`calibration` (every refit: A, k, markout, volatility, fit error, and their scale in
ticks and steps), `days` (gamma of every cell that day). Parquet with zstd level 3 and
delta-encoded timestamps; they read directly:

```sql
-- DuckDB
select coin, cell, scenario, count(*) trips, sum(pnl) usdc
from 'runtime/grid/tables/cycles/*.parquet' group by all order by usdc desc;
```

Days from the grid's creation day on were unknown when its coins and cells were chosen.
The report shows them separately (`forward/day`, `fwd low`) and takes its `candidate`
verdict from them alone; earlier days are a backtest.

## Research commands

One-off jobs use `compose.research.yml` (many cores, not part of the fleet):

```bash
docker compose -f compose.research.yml run --rm dev test --release
docker compose -f compose.research.yml run --rm dev run --release -- calibrate MNT
docker compose -f compose.research.yml run --rm dev run --release -- \
  screen --from 2026-10-02 --split 2026-11-05 --to 2026-12-05 --out runtime/screen/mine
docker compose -f compose.research.yml run --rm dev run --release -- \
  follow --dir runtime/grid_try --coins MNT --from 2026-11-01 --until 2026-12-01
```

`follow --until` is the backtest: the same code path as the service, stopped at a date.
From PowerShell, container paths pass unchanged; Git Bash rewrites a leading `/`.

## What the checks establish

| Check | Establishes |
|---|---|
| `golden_rules`, `golden_hub` | tick and lot rules, and the archive reader, equal the Python ones |
| `golden_calib` | A, k, markout, volatility and gates equal Python's on three cases; the likelihood is never worse |
| `golden_quote` | 1,794 decisions of the recursion equal Python's (action, price, value) |
| `golden_screen` | the screen equals the saved Python screen |
| `golden_replay::ledgers_match_python` | the paper exchange reproduces Python's replay fill by fill on 14 cells (558 fills) |
| `golden_replay` (other two) | the grid's tape conventions give the same ledger except near late rows; each execution flag moves fills the way its definition says, and prints what book fills cost |
| `grid` | a follower restarted mid-day and stepped irregularly equals one backtest; day 2 does not depend on day 1 |

Fixtures come from the Python implementation (`golden/gen_*.py`, run in its image). The
tests marked golden need the hub archive of 2026-12-02/03 for MNT and PAXG (`preserved/`
keeps those days).

## Model and simulation conventions

- Fills come from public prints: at our price once the queue ahead is consumed, or
  through our price, never more than the print. No market impact, no hidden liquidity.
- The pessimistic scenarios also fill an order when a book shows the other side quoted at
  or through its price. That is a bound, not a fact: a taker trading through the order
  already fills it by its print, so these extra fills need a counterparty the tape does
  not show (a repricing maker whose order is not post-only). The truth lies between the
  two rules. On the two test days the no-markout cell lost 0.19 USDC with prints only and
  1.31 with book fills on MNT (22 such fills, 5 of them followed within 17 s by a print
  that could have filled the order anyway), and 0.23 against 0.59 on PAXG (51 of 52
  fills, 19 followed by such a print). The `fills` table marks them (`book`).
- A decision sees only books already received; an order takes effect one latency later;
  a cancelled order stays exposed until its cancellation does.
- Venue-side events (prints, the book an order rests in) take effect at their exchange
  time; decisions see a book only once it was received. A row received more than 30 s
  after its exchange time (a reconnect, in practice) takes effect at its receipt and is
  counted late; a late print fills nothing and makes the exposure uncertain. An exchange
  time more than 1 s ahead of receipt is rejected and makes the next 15 s uncertain. A
  book older than 2 s is stale.
- Exposure during a capture gap forces an exit and marks the round trip unobservable.
- Funding is the asset context's rate just before the hour on its oracle price (it equals
  the settled rate in all 26 hours checked). The Python replay instead reports every hour
  as missing, because archived settlements are stamped a few milliseconds past the hour.
- An account stops for good after losing 10 USDC from its peak, liquidates a position
  worth 1 % less than at entry, and holds at most 30 minutes.

## Known limits

- PowerProb(2) gives the pessimistic queue's fills for 15-s quotes: an order that joins at
  the back has nothing behind it. It can differ only for kept quotes.
- The planner has no holding-age state, so `plan60m` plans past the 30-min limit the
  account still enforces.
- Latency spread on this PC is assumed (0.25 log units); only its median was measured.
- The model and the screen learn fill rates and markouts from prints alone. That agrees
  with the central and optimistic scenarios; under the pessimistic ones a cell meets fills
  it did not plan for. The screen's fill values are on the prints-only side.
- The report is read daily, which its bounds do not allow for. Confirm a candidate on
  later days with one decision.
- Hyperliquid's address rate limit (10,000 requests plus one per USDC traded, then one
  request per 10 s; cancels have a higher cap) is not simulated. A 50-USDC account that
  requotes every 15 s would exhaust the budget within days, but one placement per 15 s
  stays inside the throttled rate. `equity` rows carry `placed` and `cancelled` counts.
- Exposure across a hole in the capture (no fresh book for 2 s, or a row more than 30 s
  late) forces an exit and is not counted as observed; the report counts late rows.
- Not built: a live hub WebSocket feed (the follower reads the archive), two-sided
  inventory, bootstrap intervals for A and k.
