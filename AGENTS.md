# Repository Guidelines

Rust port of the constrained Avellaneda–Stoikov policy of `../AVELLANEDA_MARKET_MAKING_FREQTRADE`,
and its two-sided extension: screener, backtest and dry-run grids on Hyperliquid perps. Paper only. [README.md](README.md)
has the identity table, commands, file layout and what each check establishes.

## Hard rules

- No keys, no signing code, no order or exchange connection in this repository. Its only
  input is the hub archive (`../HYPERLIQUID_DATA/data/hub`, read-only). Do not add a
  direct Hyperliquid feed or a second tick writer.
- One writer per grid directory. `avmm_grid2` owns `runtime/grid2`; a second `follow` on
  it is refused by a file lock. `runtime/grid` is the flat/long grid removed on 2026-12-07:
  keep it, it is the identity check's reference, and do not restart it. `report` and `health` only read. For experiments use another
  `--dir`.
- A grid's specification is frozen at creation (`spec.json`). Changing cells, coins or the
  start day means a new directory, never an edit: the ledger would mix two experiments.
- The Python implementation is the reference for the ported parts. Fixtures are generated
  from it (`golden/gen_*.py`, run with the `golden` service); do not edit fixtures by hand.
  A parity test that fails is a finding about one of the two implementations: find which.
- CPU limits belong to the workspace's `cpu_limits.bat`; log rotation is the `logging`
  block in the compose files. Do not touch other projects.

## Layout

- `src/hl` venue rules, `src/data` archive reader, `src/calib` estimator (windows,
  intensity, markout, volatility, gates), `src/model` the quote model and the recursion (flat/long, and two-sided with `shorts`),
  `src/sim` event tape and account (the paper exchange), `src/run` screen, grid, report,
  `src/store` Parquet, observation cache, journal, partition mirror.
- Equations, units and validity limits sit next to the code that uses them. Known
  ceilings are marked `Ceiling:` with their upgrade path.
- `runtime/` and `preserved/` are generated and gitignored.

## Validation

Use Docker; do not rely on a host toolchain.

```bash
docker compose -f compose.research.yml run --rm dev test --release
```

After a change to the tape, the account or the estimator, the golden tests and
`tests/grid.rs` must pass unchanged; they need the hub archive of 2026-12-02/03 for MNT
and PAXG. After a change to the grid driver, also run a short backtest in a scratch
directory and read its report:

```bash
docker compose -f compose.research.yml run --rm dev run --release -- follow --dir runtime/grid_try --coins MNT --from 2026-12-02 --until 2026-12-04
```

For the services: `docker compose build`, `docker compose up -d`, then `docker compose ps`
(health) and the report. Tests and a healthy container do not establish profitability.

## Interpreting results

- Days after the grid's creation day are the forward test, and only they can make a
  `candidate`, under the judging scenario; earlier days were known when its coins and
  cells were chosen. Only the two-sided grid is followed (user decision, 2026-12-07).
- With `shorts` off the account and the recursion must stay the Python reference: the
  golden tests check it, and a rebuilt grid must equal the previous one fill for fill
  unless a change says why not:
  `docker compose -f compose.research.yml run --rm golden /golden/compare_grids.py /runtime/grid_try /runtime/grid`
  compares the sorted rows of the `fills` and `cycles` tables day by day.
- The pessimistic scenarios also fill a resting order when the book comes through it
  (`Config::book_fills`); the others, like the Python replay, fill from prints only. The
  first is a bound, the second leaves stale quotes unpunished: read both.
- A `candidate` verdict is a reason to freeze one rule and confirm it on later days with a
  single decision (the pattern of the Python repo's `FROZEN.md`), not to trade.
- Cells that abstain or lose are results. Do not tune cells until one looks profitable.

Backfill of 2026-12-06 (Oct 3 – Dec 5, 64 days, 6 coins x 11 cells, judging scenario):
no candidate in either grid. Flat/long: 8,224 round trips, -275 USDC (-6.7 bp per trip);
two-sided: 10,226 round trips, -322 USDC (-6.3 bp per trip), so quoting both sides trades
a quarter more at the same loss per trip. `no_markout` cells are stopped within days on
every coin; PAXG abstains; the best line is PUMP `rho0.1` flat/long, +3.1 USDC over 63
days at 2.6 trips a day, inconclusive. Both grids were created on 2026-12-06, so their
forward test starts on 2026-12-07 and cannot decide anything before 2026-12-21.
`runtime/grid_check` is the flat/long ledger before the two Codex reviews' fixes
(`runtime/codex_review*_20261206.md`): fills differ on 56 of 63 days, and the totals by
152 round trips of 50,287 and 0.2 USDC of 1,547.

## Code and delivery

- Four-space indentation, snake_case, uppercase constants. Smallest correct diff; reuse
  the shared loaders, clock rules and quote policy instead of a second implementation.
- A focused runnable check for non-trivial logic. Commits are short and imperative, with
  the validation evidence in the body. Stay on `main`.
- Never commit credentials, market data, parameter snapshots, databases or logs.
