# aura-fx-system

`aura-fx-system` is a neuro-symbolic XAUUSD trading research system. It combines a deterministic
risk firewall (all money arithmetic in an isolated 28-digit `Decimal` context) with purged
walk-forward LightGBM meta-labeling and a crash-safe SQLite paper-trading daemon. The ML model
may only output a calibrated setup probability; every sizing, stop, exposure and kill-switch
decision is made by pure, deterministic code that fails closed.

> **Status:** research and paper trading only. It has never placed a live order and does not
> include a live broker adapter. See the [disclaimer](#disclaimer).

## Architecture

```
 Dukascopy M15 Bid + Ask            (validated, resumable cache; live feed keeps 4-of-4 M15 hours)
            |
            v
 Causal H1 strategy & features      gold trend-pullback signal + 15 features (bars <= t only,
            |                       EURUSD partner for cross-asset USD momentum; act at t+1 open)
            v
 Purged LightGBM meta-labeler       walk-forward, 24 h purge + embargo, forward-only Platt
            |                       calibration  ->  meta_prob_eq in [0, 1]   (its ONLY output)
            v
 Deterministic RiskFirewall         28-digit Decimal; floor 0.62, <= 1 % risk, USD-exposure and
            |                       gross caps, spread guard, daily / 3-loss / 8 % DD kill-switches
            v
 SQLite PaperBroker                 one atomic WAL transaction per bar, idempotent restarts,
   + Telegram controller            broker-side SL/TP/time exits; /status /positions /pause
                                    /resume /kill /model /rollback (private chat, single id)
            |
            v
 Champion-Challenger loop           counterfactual shadow labels -> purged Challenger -> 4-gate
                                    promotion of the exact evaluated, SHA-256-registered artifact
```

The only channel from ML into risk is `TradeSignal.meta_prob`. `RiskFirewall.evaluate` is the
single mandatory gate for every order. It is pure (no I/O, no wall clock, no randomness), and any
invalid input or internal error is a rejection, never an exception that could become an
approval. The full contract, including every hard limit, is in [`CLAUDE.md`](CLAUDE.md) (mirrored
in [`AGENTS.md`](AGENTS.md)).

## Key engineering highlights

- **Zero Martingale, zero grid.** One open trade per symbol (also a `UNIQUE` constraint in
  SQLite). Losses can only shrink or pause risk. Base risk is at most 1.0 % of equity, scaled
  only *down* by confidence (0.6x to 1.0x) and drawdown (3 % -> 0.5x, 5 % -> 0.25x, 8 % ->
  permanent halt). Hard caps are `HARD_*` constants; a looser `RiskConfig` raises at
  construction.
- **Exact money math.** All-in risk includes round-turn commission; lots round *down* to the
  broker step; stops round *away* from entry; USD-base pairs are valued conservatively at the
  stop.
- **Anti-leakage by construction.** Strictly causal features with a mutation-based causality
  checker, purged + embargoed walk-forward folds, scalers / calibrators / payoff stats fitted
  inside the training fold only, and a sealed 2025-2026 Vault opened exactly once.
- **Certified simulator.** Bid/Ask-side fills, fills at the next bar's open, worst-case
  intrabar ordering (stop first), spread stress, and an 8 % drawdown latch checked at every
  open, close, entry and exit. The paper broker is tested trade-for-trade against it.
- **Crash-safe daemon.** One `BEGIN IMMEDIATE` transaction per bar, strict no-op on re-processing,
  operator flags re-checked under the write lock, a timestamped `/kill` that never flattens
  retroactively, exit-first operation when the model artifact or the EURUSD feed is unavailable,
  and a SHA-256-verified model artifact (single read, metadata bound inside the payload).
- **Deterministic news guard.** Rollover blackout plus +/-45 min around FOMC / NFP / CPI / Core
  PCE, from a versioned calendar built from official BLS / BEA / Fed schedules. It fails closed
  on a missing, empty, invalid or expired calendar.
- **Quality gates.** `mypy --strict` and `ruff` clean; **308 `pytest` tests**, offline and
  deterministic.
- **Adversarial audits.** **32 real edge-case defects** were found by independent adversarial
  audits and fixed, each with a regression test: 9 in the risk-firewall math, 7 in the backtest
  simulator, 8 in the live daemon's concurrency and fail-safe paths, and 8 in the Stage 5
  self-improvement loop (MLOps and concurrency).

## Stage 5: Safe Champion–Challenger Self-Improvement

The system can retrain itself, but only around the frozen risk firewall and the frozen model
recipe: a Challenger is the same `LGBM_REG` + forward-only Platt artifact trained on a newer data
window. Nothing in the loop can change sizing, stops or any guardrail.

- **Counterfactual shadow logger.** Every raw trend-pullback signal (traded, rejected by the ML
  floor, blocked by news / pause / overlap, or skipped in shadow-only mode) is followed on an
  isolated $10,000 reference account with the certified exit order. Its `net_r`, `mae_r` and
  label are bit-identical to an isolated backtest, so Challengers are trained and judged on
  unbiased labels, not only on the trades the current model chose. Shadow rows commit in the
  same SQLite transaction as the bar and can never be rewritten once resolved.
- **Immutable model registry.** Artifacts live in content-addressed `{model_id}_{sha256[:12]}`
  directories, published by one atomic rename and never overwritten. The SQLite registry records
  each model's SHA-256; every load checks the raw bytes against that digest *before* anything is
  unpickled. The database allows exactly one `CHAMPION`.
- **4-gate promotion, no proxy refit.** The Challenger is trained once on labels that exit before
  the evaluation window (24 h purge + embargo) and must contain data the Champion never saw
  (`NO_NEW_TRAINING_DATA` otherwise). Both models are compared head-to-head on the last 60 days
  of unseen shadow labels, counting only rows both models scored. All four gates must pass:
  (1) at least 20 scored signals and 5 Challenger trades; (2) verified artifact with a newer data
  cutoff; (3) Brier no worse than the Champion's + 0.005 and positive average R no lower than the
  Champion's; (4) 5,000-run MAE-aware Monte Carlo with P(8 % halt) <= 1 %. The *exact* artifact
  that passed is promoted, and only if the Champion it was compared against is still the
  Champion. Every decision, with the failed gates, goes to an audit log.
- **Drift auto-shield.** If the last 10 closed trades average below -0.35R or drawdown exceeds
  5 %, the daemon switches to shadow-only mode: no new entries, while exits, stops, `/kill`, the
  8 % halt and shadow logging keep running. It clears only when a Challenger is promoted or on an
  authorised `/resume`.
- **Telegram `/model` and `/rollback`.** `/model` reports the Champion, its data cutoff and
  SHA-256 prefix, shield state and the last promotion decision. `/rollback` restores the previous
  Champion after re-verifying its artifact, and refuses (changing nothing) if it is missing or
  tampered. Neither command can clear the 8 % halt or `/kill`.

Over a 2025-01-01 to 2026-11-29 offline simulation from a pre-2025 Champion, eight quarterly
cycles produced one promotion and seven rejections with explicit gate reasons; the rollback
checks (clean rollback, tampered-artifact refusal) passed. See
`scripts/run_paper_daemon.py simulate-self-improve`.

## Honest sealed out-of-sample Vault scorecard (2025-01-01 to 2026-11-29)

The candidate (gold trend-pullback, `FULL_FIXED` exits: TP 2.5R / SL 1.5 ATR / 24 h barrier, `LGBM_REG`
meta-labeler, unchanged `RiskFirewall`) was frozen before the Vault was opened. Eight expanding
quarterly folds, each trained only on labels with `exit_time < fold_start - 24h`. Live-gated
replay: $10,000 STANDARD ECN account, $7 round-turn per lot, 8 % halt terminal.
Source: `scripts/run_stage3_vault_exam.py`.

| Variant          | Spread | Trades | Win % |   PF | Avg R  | Return % | Max DD % | 8 % halt   |
|------------------|-------:|-------:|------:|-----:|-------:|---------:|---------:|------------|
| Raw Unfiltered   |   1.0x |     63 |  23.8 | 0.42 | -0.310 |    -8.16 |     8.16 | 2025-10-01 |
| Raw Unfiltered   |   1.5x |     81 |  32.1 | 0.60 | -0.124 |    -6.13 |     7.67 | -          |
| Frozen LGBM_REG  |   1.0x |     40 |  45.0 | 1.38 | +0.230 |    +4.97 |     3.40 | -          |
| Frozen LGBM_REG  |   1.5x |     38 |  50.0 | 1.72 | +0.304 |    +8.79 |     3.47 | -          |

MAE-aware block-bootstrap Monte Carlo (5,000 runs, block 3, seed 42; the open-trade adverse
excursion counts toward drawdown and the halt latch):

| Variant / spread           | Stress  | P(profit) % | P(8 % halt) % | Median return % | 5th pct return % | 95th pct Max DD % |
|----------------------------|---------|------------:|--------------:|----------------:|-----------------:|------------------:|
| Raw Unfiltered / 1.0x      | base    |        40.7 |          57.7 |           -1.79 |            -8.06 |              8.20 |
| Frozen LGBM_REG / 1.0x     | base    |        82.9 |           0.0 |           +7.12 |            -3.36 |              5.83 |
| Frozen LGBM_REG / 1.0x     | -0.15R  |        61.7 |           0.1 |           +2.03 |            -5.25 |              6.48 |
| Frozen LGBM_REG / 1.5x     | base    |        89.6 |           0.0 |           +9.27 |            -1.99 |              5.45 |
| Frozen LGBM_REG / 1.5x     | -0.15R  |        71.4 |           0.0 |           +4.00 |            -4.39 |              6.07 |

All four pre-registered gates passed (PF >= 1.30 at 1.0x and >= 1.15 at 1.5x; beats Raw; zero
halts and Max DD < 8 %; >= 15 trades).

**Read this before drawing conclusions:**

- **The model's ranking skill is weak.** Pooled out-of-sample ROC-AUC was **0.515** (0.525 on
  the raw score), and the Brier score was slightly *worse* than predicting the training base
  rate (0.2396 vs 0.2380). The improvement comes from the conservative 0.62 firewall floor
  (`pred_er >= +0.24R`) filtering a losing raw signal stream, not from sharp probabilities.
- **Returns are modest:** +4.97 % to +8.79 % over 23 months, on 38-40 trades, a small sample.
  Most of it came in 2025; 2026 added +0.88 % (1.0x) and +0.95 % (1.5x).
- **The 1.5x-spread row beating 1.0x is path dependence, not a benefit of wider spreads.**
  Wider spreads change which trades the firewall approves and sizes, which changes the
  sequence. Do not read it as robustness evidence beyond "it did not collapse".
- **Small accounts:** a $1,000 STANDARD account could take only 2 trades (69 candidates were
  below the 0.01-lot minimum). The CENT-account preset reproduces the $10,000 result.
- Past simulated performance does not predict future results.

## Quickstart

Requires Python 3.12+. On Apple Silicon, `lightgbm` needs Homebrew `libomp`.

```bash
python3.12 -m venv .venv
.venv/bin/pip install -e ".[dev]"
```

Quality gates:

```bash
.venv/bin/pytest -q
.venv/bin/mypy --strict src tests
.venv/bin/ruff check src tests scripts
```

Data (downloads Dukascopy M15 Bid/Ask into the git-ignored `data/raw/`, then runs the Stage 2
baseline):

```bash
.venv/bin/python scripts/run_stage2_baseline.py
```

Paper daemon:

```bash
.venv/bin/python scripts/run_paper_daemon.py train-artifact     # frozen, checksummed model
.venv/bin/python scripts/run_paper_daemon.py replay --days 90   # point-in-time SQLite replay
```

`run-once` processes newly closed H1 bars (including shadow tracking and the drift shield),
runs a Challenger cycle when one is due (every 90 days, or after the drift shield trips; time
boxed and isolated so it can never break the tick), and exits. Schedule it hourly (for example
with `launchd` or `cron` at :05). Telegram is optional; without both variables it runs in dry
mode.

```bash
export AURA_TELEGRAM_BOT_TOKEN="<your bot token>"
export AURA_TELEGRAM_CHAT_ID="<your private chat id>"
.venv/bin/python scripts/run_paper_daemon.py run-once
```

Self-improvement:

```bash
.venv/bin/python scripts/run_paper_daemon.py shadow-status            # champion, shield, shadow counts, audit log
.venv/bin/python scripts/run_paper_daemon.py check-retrain --dry-run  # Champion vs Challenger scorecard, zero writes
.venv/bin/python scripts/run_paper_daemon.py simulate-self-improve    # 2025 -> now, quarterly, scratch DB
```

Never commit tokens. `.env` files, `data/`, SQLite databases, Parquet caches and model
artifacts are git-ignored.

## Repository layout

```
src/risk/        deterministic RiskFirewall (the gate)
src/data/        Dukascopy Bid/Ask loader, validator, zero-leakage H1 resampler
src/strategy/    strictly causal setup detectors
src/backtest/    Bid/Ask backtest engine (every entry through the firewall)
src/ml/          features, purged meta-labeler, evaluator, Monte Carlo, model artifact store,
                 model registry, challenger promotion gate
src/macro/       deterministic news / rollover guard
src/execution/   broker protocol, SQLite state, paper broker, shadow tracker, feeds, Telegram
config/          versioned USD macro calendar
scripts/         stage runners and the paper daemon CLI
tests/           308 offline, deterministic tests
```

## Disclaimer

This is research and paper-trading software, provided for educational purposes. It is **not
financial advice** and not an offer or recommendation to trade any instrument. Trading leveraged
products such as spot gold and FX carries a high risk of losing more than you invest. The
results above are simulations on historical data, with modelled spreads and commissions; they
do not include all real-world costs (slippage beyond the model, swaps, outages, broker
behaviour). Use at your own risk. The authors accept no liability for any loss.

## License

[MIT](LICENSE)
