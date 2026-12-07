# Avellaneda–Stoikov market maker for Hyperliquid perps, in Rust (paper only)

A screener, a backtest and a dry-run grid for the constrained Avellaneda–Stoikov policy
of the sibling Python project (`../AVELLANEDA_MARKET_MAKING_FREQTRADE`): the flat/long
policy that bot runs, ported exactly, and its two-sided extension (a bid and an ask, long
or short one position) that Freqtrade cannot run. The grid runs the two-sided policy.

It holds no keys, sends no orders and opens no exchange connection. Its only input is the
public-data archive written by `../HYPERLIQUID_DATA` (mounted read-only). It never goes
live by itself: it produces evidence for a person to decide on.

| | |
|---|---|
| Folder | `AVELLANEDA_MARKET_MAKING_RUST` |
| Compose project | `avellaneda-rust` (`docker-compose.yml`) |
| Containers | `avmm_grid2` (dry-run grid, two-sided), `avmm_screen` (daily re-screen) |
| Image | `avellaneda_market_making_rust:local`, built from `Dockerfile` |
| Binary | `avmm` (`calibrate`, `screen`, `follow`, `report`, `health`) |
| Ports | none; the report is a file, `runtime/grid2/report/index.html` |

## What runs

**`avmm_grid2`** advances simulated accounts through the hub archive, about three minutes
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
- Only complete days after the day the grid was created can make a `candidate`, and only
  under the judging scenario. It takes 14 days on which the market was observed (a current
  book at 90 % of the decision instants), 100 round trips no capture gap touched, and a
  lower bound above zero that allows for all coin x cell lines being tried at once (see
  the report's footer).
- rho is the model's risk penalty over the horizon in units of one maker fee. Gamma for a
  rho cell is fixed per coin and day from the median realized volatility of the seven
  days before, so the same rho means the same thing on a quiet and on a wild coin.
- Parameters (A, k, markout, volatility) are refitted every 15 minutes from the previous
  24 hours and used 15 s after their cutoff.

The policy is two-sided: a flat account rests a bid and an ask, chosen together; it is
then long or short one position, never more, and manages a short as it manages a long,
mirrored. A flat/long grid with the same coins, cells and scenarios (`avmm_grid`,
`runtime/grid`) ran until 2026-12-07 and was then removed: only the two-sided grid is
followed. Its ledger stays as the reference of the identity check (AGENTS.md).

**`avmm_screen`** runs once a day: it ranks every perp in the archive by the fee-net value
of a maker fill at fixed distances (selection days, then a holdout it never chose on),
caches each coin's new day of observations (`runtime/obs`, which outlives the hub's
90-day retention), and mirrors the grid coins' raw archive hours into `preserved/`.

## Start, stop, look

```bash
docker compose build            # also runs the unit checks
docker compose up -d
docker compose ps               # each service reports healthy / unhealthy
docker compose exec avmm-grid2 avmm report --dir /data/grid2
docker compose logs -f avmm-grid2
```

Health is more than liveness: `avmm health` fails when the heartbeat stops, when a coin
falls behind the hub without catching up, or when a coin cannot be read (an archive that
is not mounted counts as that, not as an empty market). The same block heads the report
page, which also says per coin on how many days the market was observed. A grid far behind (first start, or after the fleet was stopped) is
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
runtime/grid2/spec.json           cells, scenarios, coins, start day, creation day
runtime/grid2/state.json          checkpoint: market state and every account
runtime/grid2/status.json         health
runtime/grid2/report/index.html   the report (reloads itself); summary.csv has every account
runtime/grid2/journal/<table>/<day>.jsonl         the open day, fsynced before each checkpoint
runtime/grid2/tables/<table>/date=<day>.parquet   closed days
runtime/grid/...                  the removed flat/long grid, same layout (closed days to 2026-12-06)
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
from 'runtime/grid2/tables/cycles/*.parquet' group by all order by usdc desc;
```

Days after the grid's creation day were unknown when its coins and cells were chosen.
The report shows them separately (`forward/day`, `fwd low`) and takes its `candidate`
verdict from them alone; earlier days, and the creation day, are a backtest.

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
For other cells, coins or scenarios, copy a grid's `spec.json`, edit it and start a new
directory with `follow --dir <new> --spec <file>`.
From PowerShell, container paths pass unchanged; Git Bash rewrites a leading `/`.

## What the checks establish

| Check | Establishes |
|---|---|
| `golden_rules`, `golden_hub` | tick and lot rules, and the archive reader, equal the Python ones |
| `golden_calib` | A, k, markout, volatility and gates equal Python's on three cases; the likelihood is never worse |
| `golden_quote` | 1,794 decisions of the recursion without shorts equal Python's (action, price, quantity, value); with shorts, on the same books, the plan is never worth less, quotes stand on their own side of mid, and a short is covered, quoted and held as a long is |
| `model::two_sided` (unit) | the recursion equals enumerating every plan, flat, long and short, with and without shorts; a mirrored market gives the mirrored plan; a short receives funding |
| `golden_screen` | the screen equals the saved Python screen |
| `golden_replay::ledgers_match_python` | the paper exchange reproduces Python's replay fill by fill on 14 cells (558 fills) |
| `golden_replay` (grid tape, flags) | the grid's tape conventions give the same ledger except near late rows; each execution flag moves fills the way its definition says, and prints what book fills cost |
| `golden_replay` (two-sided) | on a real day reflected about a price, a two-sided account produces the reflected ledger fill for fill (book fills, partial fills, fills that cross from long to short, passive and holding-limit exits, gaps, funding); the 1 % stop and the midnight liquidation close a short as they close a long; the two-sided model stays within one position |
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
- Exposure during a capture gap forces an exit and marks the round trip unobservable. So
  does a print that reaches a resting order while the book is stale, and an order accepted
  with no current book (whether it would have been rejected as post-only is unknown);
  the Python replay has neither of these two rules, and the parity days do not meet them.
  The mark falls on whatever the account holds when the gap is noticed, also an order
  still on its way or one placed after a late print happened: it can label too many
  round trips unobservable, not too few.
- Funding is the asset context's rate just before the hour on its oracle price (it equals
  the settled rate in all 26 hours checked). The Python replay instead reports every hour
  as missing, because archived settlements are stamped a few milliseconds past the hour.
- An account stops for good after losing 10 USDC from its peak, closes a round trip that
  has lost 1 % of its entry notional, and holds at most 30 minutes.
- At 00:00 UTC every position is closed at once into the visible book, before that hour's
  funding. A real exit would take one latency and pay or receive that funding.
- The re-entry lock runs from the first decision after a round trip to the next boundary
  of the lock interval, as in the Python bot; the `no_lock` cell still skips one decision.
- Two-sided: the bid and the ask leave in one request (one latency). A fill larger than
  the position it meets closes that round trip and opens the next, and is two rows in
  `fills`, one for each. A short is sized like a long (the stake at the best bid), covered
  by buying into the asks, and receives the funding a long pays.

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
- An account knows its own fills at once. A real bot learns of them a network delay
  later: 3.6 % of maker fills fall within 0.5 s before a decision (7.5 % within 1 s), and
  there the simulated account already quotes its exit where a real one would still
  re-quote the side that filled. This is optimistic; weigh it when reading a candidate.
- A decision needs the visible five levels to hold one position (both sides when
  two-sided); otherwise nothing is sent, also for a protective exit, until they do. The
  `equity` rows count such decisions (`undecided`), blocked protective exits included.
  Over the 64 days of the backfill the most were on HYPE: 498 flat/long and 1,556
  two-sided, of 24 million decisions by its 66 accounts. A marketable order that does not fully
  execute rests at its limit until the next decision. Likewise, while the stake buys
  less than the venue's minimum at the current price the model quotes nothing, not even
  an exit for a position it holds; the stop and the 30-minute limit still close it.
- The model plans as a bot that runs on: it does not know that the evaluation closes
  every position at 00:00 UTC, so in the last steps of a day it still weighs the funding
  of an hour it will not hold through. It values re-entry after closing at the book from
  the lock boundary that follows the decision, where the account waits for the one that
  follows the next decision (a difference in one step of sixty, inherited from Python).
- `keep_quote`, two-sided: when one of the two quotes changes, both are cancelled and the
  unchanged one rejoins the back of its queue. That cell is understated under the queue
  models (not under `optimistic`).
- A position that could not be closed at midnight (no current book) closes on the next
  day and its whole result, marked unobservable, is booked there, the creation day's
  last one on the first forward day included.
- An invalid archive row (an empty or crossed book) stops that coin until someone looks:
  the read fails closed, as the Python loader does. None occurred in 64 days of six coins
  or in the 98-coin screen.
- The daily bound treats days as independent observations.
- The two-sided model holds one position each way, takes fills on the two sides within a
  step as independent, and charges a flat account with two quotes both one-sided risk terms.
- The markout of a `markout60s` or `markout300s` cell is the mid that long after the
  start of the 15-s window the fill fell in, not after the fill itself.
- Not built: a live hub WebSocket feed (the follower replays the same rows from the
  archive a few minutes later, with the hub's own receipt clock), positions larger than
  one stake, bootstrap intervals for A and k.
