# Avellaneda–Stoikov market making on Hyperliquid perps — a Rust research engine

`avmm` measures, on recorded public Hyperliquid data, whether a constrained
Avellaneda–Stoikov market maker would make money as a maker, and it does so without
fooling itself. It has three parts:

- a **screener** that ranks every perp by what a resting maker fill is worth after fees;
- an **online calibration** of the model's parameters: order-arrival intensity `A, k`,
  post-fill markout `m(δ)` and volatility `σ`;
- a **dry-run grid**: hundreds of simulated accounts (coins × parameter cells × execution
  scenarios) that follow the market a few minutes behind real time on a realistic paper
  exchange, with a pre-registered rule for when a result counts.

It is a Rust port and extension of the Python/Freqtrade bot
[AVELLANEDA_MARKET_MAKING_FREQTRADE](https://github.com/djienne/AVELLANEDA_MARKET_MAKING_FREQTRADE).
The flat/long policy that bot runs is ported exactly and checked decision by decision
against it. The extension quotes **both sides**, long or short one position, which
Freqtrade cannot do.

> **Paper only.** The repository holds no keys and no signing code, sends no orders and
> opens no exchange connection. Its only input is a read-only archive of public market
> data. It produces evidence for a person to decide on; it never trades.

## Contents

- [Findings so far](#findings-so-far)
- [How it works](#how-it-works)
- [The model](#the-model)
- [The paper exchange](#the-paper-exchange)
- [The dry-run grid](#the-dry-run-grid)
- [Running it](#running-it)
- [Outputs and storage](#outputs-and-storage)
- [Validation](#validation)
- [Code layout](#code-layout)
- [Known limits](#known-limits)

## Findings so far

These are research results, including the negative ones. All amounts are for one 50-USDC
position, after Hyperliquid's base-tier maker fee of 1.5 bp.

**Screen (98 perps, 2026-09-08 → 12-06, last 14 days held out).** The median maker fill
from the touch out to 30 bp from mid **loses about 4–6 bp** on every side and markout
horizon. That is adverse selection: the price moves against a filled quote by more than the
quote earned. Only deep quotes, 50–120 bp from mid, which catch wicks that rebound, show
positive medians, at about one fill a day or less. Of 4,835 market × distance × horizon
cells, 125 have a 95 % lower bound above zero on the selection days. With no edge
anywhere, about 242 would be expected by chance. After a Bonferroni correction 10 remain,
and their holdout values are mixed.

**Grid backfill (2026-10-03 → 12-05, 64 days, 6 coins × 11 cells).** Judged under the
pessimistic scenario, no cell is a candidate:

| Policy | Round trips | Net | Per trip |
|---|---:|---:|---:|
| flat/long (ported) | 8,224 | −275 USDC | −6.7 bp |
| two-sided | 10,226 | −322 USDC | −6.3 bp |

Quoting both sides trades a quarter more at about the same loss per trip. Cells without
the markout term (classic A–S, which ignores adverse selection) hit their drawdown stop
within days on every coin. With the markout term the model mostly **abstains** on PAXG:
it finds no quote worth its fee. The best line in both policies is PUMP with `rho0.1`:
+3.1 USDC flat/long (2.6 trips a day) and +1.2 USDC two-sided (3.5 trips a day), both
inconclusive.

**Two-sided drawdown comparison (2026-10-03 through 2026-12-12).** The original grid
above used a fixed 10 USDC stop. Replaying the same 71 days under both rules gave these
totals across the 66 accounts in the pessimistic Windows scenario.

| Stop from peak equity | Accounts stopped | Round trips | Net USDC |
|---|---:|---:|---:|
| 10 USDC | 24 | 10,274 | −324.48 |
| 30% | 0 | 41,076 | −1,707.32 |

All 24 accounts that reached the old stop lost more when allowed to continue. The other
42 had identical results. The new grid was created on December 12, so its forward test
starts on December 13. The earliest possible candidate verdict is December 27, after
14 complete observed days.

## How it works

```
 public Hyperliquid data, archived as Parquet (L2 books, trades, asset contexts, funding)
        │  read-only
        ▼
 ┌──────────────────────────────────────────────────────────────────────────────────────┐
 │ avmm screen     every perp, every day: fee-net value of a maker fill by distance and │
 │                 markout horizon; selection days, then a holdout it never chose on    │
 │ avmm calibrate  A, k, m(δ), σ for one coin from the 24 h before a cutoff             │
 │ avmm follow     the grid: one event tape per coin, every account replayed on it,     │
 │                 a refit every 15 min, decisions every 15 s; a backtest with --until  │
 └──────────────────────────────────────────────────────────────────────────────────────┘
        │
        ▼
 journal (JSON lines, fsynced) ──▶ Parquet tables per day ──▶ report (HTML, CSV) + health
```

A backtest and the live dry run are **the same code path**. `follow --until <day>` stops
at a date. Without `--until` it catches up to what the archive has published and then
keeps following it, about three minutes behind the market. It resumes from its checkpoint
after a restart, and a restarted follower produces the same ledger as one uninterrupted
backtest (tested).

## The model

Every 15 s an account is flat, long one position or (two-sided) short one. Backward dynamic
programming over a 30-minute planning horizon chooses what to rest in the book. Quantities
are in base units and wealth in USDC.

```text
fill probability   p(δ)  = 1 − exp(−A·e^(−kδ)·Δt)         Δt = 15 s, δ = distance from mid
unfilled share     occ(δ) = expected fraction of the step the quote is still resting
fill value         q·(δ + m(δ)) − maker fee                m(δ) = measured post-fill mid move
risk per step      ½·γ·q²·Var[ΔP over the step]

flat[i]  = flat[i+1] + max over bid b, ask a (either may be absent) of  B(b) + A(a) + p_b·p_a·C
    B(b) = p_b·(bid value + long[i+1]  − flat[i+1]) − risk·(1 − occ_b) − funding·p_b
    A(a) = p_a·(ask value + short[i+1] − flat[i+1]) − risk·(1 − occ_a) + funding·p_a
    C    = flat[unlock] + flat[i+1] − long[i+1] − short[i+1]      both filled within the step
long[i]  = max( close at the visible book, then flat[unlock];
                wait: long[i+1] − risk − funding;
                one ask a: p_a·(ask value + flat[unlock]) + (1 − p_a)·long[i+1] − risk·occ_a − funding·(1 − p_a) )
short[i] = the mirror: cover at the asks, wait, or one bid; a short receives the funding a long pays
```

- **Joint quotes.** The best bid/ask pair is found exactly: an upper convex hull of the
  candidate asks is walked once per step instead of enumerating all pairs. A unit test
  checks this against brute-force enumeration of every plan.
- **Without shorts** there is no ask entry and no short state. The recursion is then the
  Python bot's flat/long policy term by term, and 1,794 reference decisions agree.
- **Arrival intensity.** In each 15-s window, the deepest full-size crossing `D` has
  `P(D < d) = exp(−A·Δt·e^(−kd))`. Depths are known to the tick, so the likelihood is
  interval-censored and depends on the data only through counts per tick bin. A fit
  costs O(bins), not O(windows), and runs by damped Newton.
- **Markout.** `m(δ)` is the mean mid move 15 s (or 60 s, 300 s) after fills at distance δ,
  measured on the same windows. It is supported only where at least 20 observations exist,
  and quotes are limited to supported distances.
- **Volatility.** A one-hour-half-life EWMA of squared 5-s log returns. It reproduces
  pandas `ewm(adjust=False)`, including the gaps.
- **Refits.** A, k, markout and volatility are refitted every 15 minutes from the previous
  24 hours. Each refit takes effect 15 s after its cutoff, and fails closed, through the
  Python bot's gates, when the data cannot identify the parameters.
- **Scale, not raw γ.** The grid sets risk aversion through the dimensionless
  **risk ratio**, the model's risk penalty over the horizon in units of one maker fee:

  ```text
  ρ = γ · (q·P) · V(T) / (2·f)          q·P = stake, V(T) = log-return variance over the horizon, f = maker fee
  ```

  ρ far below 1 cannot change a decision; near 1 the risk term competes with the fee. At
  the reference γ = 2/USDC the last week's refits give medians from about 1 (PAXG) to
  about 28 (PUMP), so one γ means very different things on different coins. A ρ cell
  instead fixes γ per coin and day from the median realized volatility of the seven days
  before, so the same ρ means the same thing on a quiet coin and on a wild one.

## The paper exchange

The simulator is the part that decides whether a result means anything. It is a port of
the Python replay, extended for the dry run.

- **Fills come from public prints, never from our own demand.** A resting order fills
  from prints at its price once the queue ahead of it is consumed, or from prints through
  its price. A fill never exceeds the printed volume. Market impact and hidden liquidity
  are not modelled.
- **Clocks.** Venue events (prints, and the book an order rests in) act at their exchange
  time. A decision sees only books already received. An order takes effect one latency
  later, and a cancelled order stays exposed until the cancellation lands.
- **Latency** comes from two profiles measured on real Hyperliquid orders: `tokyo`, a
  server in Tokyo (lognormal, median 0.52 s), and `windows`, a home PC (median 0.95 s). They
  are drawn per action from a seeded generator, so a run is reproducible. The Tokyo spread
  is fitted to 20 real orders; the home PC's (0.25 log units) is assumed, as only its
  median was measured.
- **Venue rules** are applied at acceptance:
  - tick size (5 significant figures, at most `6 − szDecimals` decimals) and lot size;
  - the 10-USDC minimum, except for full reduce-only closes;
  - post-only (ALO) rejection of an order that would cross.
- **Protective exits.** A 1% loss of entry notional or 30 minutes in a position triggers
  an exit. Each two-sided account starts with 1,000 USDC of simulated equity and trades
  up to 50 USDC per position. Equity includes the cost of closing at the received book.
  At 30% drawdown from its highest equity, the account exits and stops permanently.
  A peak of 1,200 USDC gives a stop at 840 USDC. The flat/long reference and older grids
  keep the fixed 10 USDC drawdown stop.
- **Funding** is charged at each hour at the asset context's rate on the oracle price.
- **Data holes are not free money.** A book older than 2 s is stale. Exposure during a
  capture gap forces an exit and marks the round trip *unobservable*. So does a print
  reaching a resting order while the book is stale. A row received more than 30 s after
  its exchange time is counted late. Reports give both the observed and the all-trips
  view.
- **Days are independent.** At 00:00 UTC every position is closed into the visible book,
  so each UTC day is one observation of a rule.
- **Two-sided accounts.** The bid and the ask leave in one request, which costs one latency.
  A fill larger than the position it meets closes that round trip and opens the next, and
  is booked as two rows.

## The dry-run grid

One account is one parameter **cell** under one execution **scenario** on one coin, with
a 50 USDC position cap. The running grid covers six coins (PUMP, PURR, MNT, AERO, HYPE, PAXG)
× 11 cells × 6 scenarios, or 396 accounts. All cells run the two-sided policy.

**Cells** vary one thing at a time around the reference policy. The reference is
γ = 2/USDC, a 30-min planning horizon, a 15-s markout, a 15-min re-entry lock, and
cancel/replace every 15 s.

| Cell | Changes |
|---|---|
| `base` | nothing (the ported policy) |
| `rho0.1`, `rho1`, `rho10` | risk ratio ρ, so γ varies by coin and day |
| `plan10m`, `plan60m` | planning horizon |
| `markout60s`, `markout300s` | markout horizon |
| `no_markout` | no markout term: classic A–S, the adverse-selection reference |
| `no_lock` | no re-entry lock |
| `keep_quote` | an unchanged quote stays in the book and keeps its queue place |

**Scenarios** cross an execution assumption with a latency profile. They are not
hypotheses. They show how much of a result is the assumption.

| Queue | Rule |
|---|---|
| `pessimistic` | back of the queue; also filled whenever the book comes through the order |
| `central` | PowerProb(2) queue position; filled by prints only (the Python replay's rule) |
| `optimistic` | front of the queue; prints only |

Each queue rule runs with both latency profiles, `tokyo` and `windows`.

**Verdicts.** Every account is judged on complete UTC days under `pessimistic_windows`,
the most conservative scenario. Only days after the grid's creation can make a
**candidate**, because earlier days were known when its coins and cells were chosen. A
candidate needs all of:

- at least 14 forward days on which the market was observed (a fresh book at ≥ 90 % of
  decision instants);
- at least 100 observable round trips;
- a one-sided 95 % lower bound on mean daily P&L above zero, with a Bonferroni correction
  over every coin × cell line;
- a positive result without its two best trips, and on observable trips alone.

Other verdicts are `abstains` (fewer than one round trip a day), `stopped`, `negative` and
`inconclusive`. A candidate is a reason to freeze one rule and confirm it on later days
with a single decision. It is not a reason to trade.

## Running it

**Requirements.**
- Docker with Compose. Builds and checks run in containers; no host toolchain is needed.
- A Hyperliquid archive in this layout (written here by a separate capture service):

```
<hub>/events/<COIN>/<stream>/<YYYY-MM-DD>/<HH>/*.parquet      HH = UTC hour of receipt
    streams:  l2_fast (l2Book frames), trades, activeAssetCtx, funding
    columns:  event_id, exchange_ms, received_ns, payload (the native WebSocket frame, JSON)
```

`docker-compose.yml` mounts it from `../HYPERLIQUID_DATA/data/hub`; point that volume
elsewhere if yours lives elsewhere. Rows are deduplicated on `event_id`, so a later merged
`compact-*.parquet` may coexist with the parts it replaces.

**Services** (`docker-compose.yml`, project `avellaneda-rust`):

| Container | Command | Role |
|---|---|---|
| `avmm_grid2` | `follow --dir /data/grid2_dd30 --shorts …` | the two-sided dry-run grid |
| `avmm_screen` | `screen --every-hours 24 …` | daily re-screen of every perp; caches each day's observations and mirrors the grid coins' raw archive hours before the archive's 90-day retention |

```bash
docker compose build                 # also runs the unit tests
docker compose up -d
docker compose ps                    # healthy / unhealthy
docker compose exec avmm-grid2 avmm report --dir /data/grid2_dd30
docker compose logs -f avmm-grid2
```

**Health is more than liveness.** `avmm health` (the Docker healthcheck) fails when the
heartbeat stops, when a coin falls behind the archive without catching up, or when a coin
cannot be read. An unmounted archive counts as unreadable, not as an empty market. The
same block heads the report page.

A grid catching up after downtime stays healthy. It advances an hour of market time per
step, and a market day costs about 200 CPU-seconds.

**Research jobs** use `compose.research.yml`. Those are one-off containers that may use
every core:

```bash
docker compose -f compose.research.yml run --rm dev test --release
docker compose -f compose.research.yml run --rm dev run --release -- calibrate MNT
docker compose -f compose.research.yml run --rm dev run --release -- \
  screen --from 2026-10-02 --split 2026-11-05 --to 2026-12-05 --out runtime/screen/mine
docker compose -f compose.research.yml run --rm dev run --release -- \
  follow --dir runtime/grid_try --coins MNT --from 2026-11-01 --until 2026-12-01 --shorts
```

A grid's coins, cells, scenarios, drawdown rule and start day are frozen in its `spec.json`
at creation. New `--shorts` grids use `drawdown_fraction: 0.30`. An absent or null field
keeps the fixed 10 USDC stop. A grid refuses a different specification or a second writer.
For a different experiment, copy a `spec.json`, edit it, and start a new
directory with `follow --dir <new> --spec <file>`. From PowerShell, container paths pass
unchanged; Git Bash rewrites a leading `/`.

## Outputs and storage

```
runtime/grid2_dd30/spec.json         cells, scenarios, coins, drawdown rule, start day, creation day
runtime/grid2_dd30/state.json        checkpoint: market state and every account
runtime/grid2_dd30/status.json       health
runtime/grid2_dd30/report/index.html the report (reloads every minute); summary.csv has every account
runtime/grid2_dd30/journal/<table>/<day>.jsonl          the open day, fsynced before each checkpoint
runtime/grid2_dd30/tables/<table>/date=<day>.parquet    closed days
runtime/grid2/...                  original two-sided grid with the 10 USDC stop, kept for comparison
runtime/grid/...                   the flat/long grid, run until 2026-12-07; kept as the parity reference
runtime/screen/latest/             summary.txt, markets.json, errors.json, status.json
runtime/obs/                       per coin and day: one-second mids and trades
preserved/events/...               mirrored archive hours of the grid coins, archive layout
```

- **Crash safety.** The open day is an append-only journal. The checkpoint records each
  journal file's length. After a crash, lines beyond it are cut and the same work rewrites
  them, so the ledger never has a fill twice and never misses one.
- **Tables.** Closed days become one Parquet file per table and day:
  - `fills`;
  - `cycles` (round trips);
  - `equity` (every 15 minutes per account, with order counts and undecided decisions);
  - `calibration` (every refit: A, k, markout, volatility, fit error, and their scale in
    ticks and steps);
  - `days` (γ of every cell that day).
- **Format.** zstd level 3 with delta-encoded timestamps: compact, and fast to read
  directly:

```sql
-- DuckDB
select coin, cell, scenario, count(*) trips, sum(pnl) usdc
from 'runtime/grid2_dd30/tables/cycles/*.parquet' group by all order by usdc desc;
```

## Validation

Each check fails if the property in its row breaks. Fixtures are generated by the Python
reference implementation (`golden/gen_*.py`, run in its own image) and never edited by hand.

| Check | Establishes |
|---|---|
| `golden_rules`, `golden_hub` | tick and lot rules, and the archive reader, equal the Python ones |
| `golden_calib` | A, k, markout, volatility and gates equal Python's; the likelihood is never worse |
| `golden_quote` | 1,794 decisions without shorts equal Python's (action, price, quantity, value); with shorts, on the same books, the plan is never worth less, quotes stand on their own side of mid, and a short is handled as a long is |
| `model::two_sided` (unit) | the recursion equals brute-force enumeration of every plan, flat, long and short, with and without shorts; a mirrored market gives the mirrored plan |
| `golden_screen` | the screen equals the saved Python screen |
| `golden_replay` (parity) | the paper exchange reproduces Python's replay fill by fill on 14 cells (558 fills) |
| `golden_replay` (flags) | each execution flag moves fills the way its definition says |
| `golden_replay` (two-sided) | a real day reflected about a price gives the reflected ledger, fill for fill, including partial fills, fills crossing from long to short, stops, gaps and funding |
| `grid` | a follower restarted mid-day and stepped irregularly equals one backtest; day 2 does not depend on day 1 |
| `golden/compare_grids.py` | a rebuilt grid equals the previous one, day by day, row by row (`fills`, `cycles`) |

```bash
docker compose -f compose.research.yml run --rm dev test --release
```

The golden tests need the archive days 2026-12-02 and 2026-12-03 for MNT and PAXG.
`preserved/` keeps them. Passing tests and a healthy container show that the code does
what it says. They do not show that the strategy is profitable.

## Code layout

One scientific idea per module. Equations, units and validity limits sit next to the code
that uses them, and known ceilings are marked `Ceiling:` with their upgrade path.

```
src/hl/      venue rules (tick, lot, minimum notional) and native message types
src/data/    archive reader: hour partitions, dedup on event_id, publication watermark
src/calib/   15-s windows, intensity MLE, markout, EWMA volatility, gates
src/model/   quote.rs (fill probability, fill value, risk), two_sided.rs (the recursion)
src/sim/     tape.rs (one total order of events), account.rs (the paper exchange and ledger)
src/run/     screen.rs, grid.rs (follow/backtest), report.rs (verdicts, health)
src/store/   Parquet, journal, observation cache, partition mirror
tests/       golden parity against Python, grid restart equality
golden/      fixture generators (Python), fixtures, grid comparison
```

Rust 1.92. Main dependencies: arrow/parquet (zstd), rayon, serde, clap, chrono.

## Known limits

- **Queue position is modelled, not observed.** PowerProb(2) gives the pessimistic
  queue's fills for 15-s quotes, because an order joining at the back has nothing behind
  it. The two can differ only for kept quotes.
- **Book fills are a bound.** The pessimistic scenarios also fill an order when the book
  shows the other side at or through its price. That needs a counterparty the tape does
  not show, so the truth lies between the two rules. The `fills` table marks these fills
  (`book`).
- **Own fills are known at once.** A real bot learns of a fill a network delay later.
  3.6 % of maker fills fall within 0.5 s before a decision, where the simulated account
  already quotes its exit. This is optimistic.
- **Learning from prints.** The model and the screen learn fill rates and markouts from
  prints alone. Under the pessimistic scenarios a cell meets fills it did not plan for.
- **Planning horizon.** The planner has no holding-age state, so `plan60m` plans past the
  30-minute limit the account still enforces. The planner also does not know that the
  evaluation closes every position at 00:00 UTC.
- **Two-sided approximations.**
  - Fills on the two sides within one step are taken as independent.
  - A flat account with two quotes is charged both one-sided risk terms, which is
    cautious.
  - In `keep_quote`, a change to one quote re-queues both.
- **Rate limits are not simulated.** Hyperliquid's address limit is 10,000 requests plus
  one per USDC traded, then one request per 10 s. Requoting 50 USDC every 15 s
  would exhaust the budget within days, but one placement per 15 s stays inside the
  throttled rate. `equity` rows count placements and cancellations.
- **Visible depth.** A decision needs the visible five levels to hold one position.
  Otherwise nothing is sent, not even a protective exit, until they do. The `equity` rows
  count these decisions: at most 1,556 of 24 million over 64 days.
- **Statistics.** The daily bound treats days as independent, and the report is read
  daily, which the bound does not allow for. That is why a candidate must be confirmed
  once, on later days.
- **Data errors stop a coin.** An invalid archive row (an empty or crossed book) stops
  that coin until someone looks: the read fails closed. None occurred in 64 days of six
  coins or in the 98-perp screen.
- **Not built.**
  - Positions larger than one stake.
  - Bootstrap intervals for A and k.
  - A live WebSocket feed: the follower replays the same rows from the archive a few
    minutes later, with the archive's own receipt clock.
