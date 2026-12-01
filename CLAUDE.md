# aura-fx-system — Agent & Contributor Contract

Institutional-grade, fully autonomous XAUUSD + major FX trading system (Python 3.12+).

> This file is mirrored verbatim in `CLAUDE.md` and `AGENTS.md`. Edit both together;
> they must stay byte-identical.

## Architecture: Neuro-Symbolic, strictly separated

| Layer | May do | May NEVER do |
|-------|--------|--------------|
| **Neuro (AI/ML)** — `src/ml/` | Output a calibrated *setup probability* (`meta_prob` in `[0, 1]`). | Choose size, SL/TP, leverage, or bypass/override any guardrail. |
| **Symbolic (deterministic)** — `src/risk/`, `src/execution/` | All risk, sizing, exposure, order construction, and execution guardrails. | Use randomness, wall-clock reads inside pure logic, or any learned/fitted parameter. |

The only channel from ML into risk is `TradeSignal.meta_prob`. `src/risk/firewall.py`
(`RiskFirewall.evaluate`) is the single mandatory gate every order passes through.
It is pure and deterministic: identical inputs ⇒ identical `RiskDecision`, and it
**fails closed** (any invalid/corrupted input or internal error ⇒ rejection, never an exception
that could be swallowed into an approval).

### Payoff-Equivalent Firewall Bridge (Stage 3)
- `RiskFirewall` is untouched and keeps enforcing `meta_prob >= 0.62` (and the `0.6×..1.0×`
  confidence scaling) exactly as written; the floor was designed around a 1:1 payoff.
- For asymmetric R:R strategies (e.g. `FULL_FIXED` with a 2.5R TP), a raw win probability is
  not comparable to that floor. Stage 3 therefore passes the **1:1 payoff-equivalent
  probability**
  `meta_prob_eq = (1 + clip(pred_er, -1, 1)) / 2`, where
  `pred_er = p_win × avg_win_r − (1 − p_win) × avg_loss_r` and `p_win`, `avg_win_r`,
  `avg_loss_r` are calibrated / estimated **inside the purged training fold only**.
- Consequences: a 1:1 payoff reduces exactly to `meta_prob_eq = p_win`; clearing the 0.62 floor
  requires `pred_er >= +0.24R`, and `meta_prob_eq = 0.80` (1.0× size) requires `+0.60R`.
- The raw calibrated `p_win` is logged separately (with the uncalibrated model score) and is
  what ROC-AUC / Brier auditing uses; `meta_prob_eq` is only the firewall input. A missing or
  non-finite prediction fails closed to `meta_prob = 0.0` (rejected).

## NON-NEGOTIABLE INVARIANTS

These are hard-coded as `HARD_*` constants in `src/risk/firewall.py`. `RiskConfig` may only be
configured **tighter** than these limits — any looser value raises `ValueError` at construction.
No PR, agent, config file, CLI flag, or "temporary override" may relax them.

### 1. Position structure
- **ZERO Martingale.** Risk multipliers never increase *as a function of losses*: losses can
  only *reduce* (drawdown throttle) or *pause* (kill-switches) risk. For identical signal inputs,
  size after a loss is never larger — it strictly shrinks as equity falls, because risk is a
  percentage of current equity.
- **ZERO grid / averaging.** No adding to, averaging into, or layering a position.
- **Max 1 open trade per symbol** (either direction — no same-symbol hedging either).

### 2. Risk per trade and correlated exposure
- **Base risk ≤ 1.0 % of equity per trade.** Confidence scaling and drawdown throttling only ever
  multiply this *down* (multiplier ∈ `[0, 1]`).
- **Deterministic confidence scaling:** `meta_prob` maps linearly from `0.6×` (at the floor) to
  `1.0×` (at `meta_prob_full_size`, default 0.80), clamped — **never above 1.0×**.
- **AI meta-probability floor: 0.62.** Below it, no trade. The floor may be raised, never lowered.
- **Strict symbol allowlist:** only symbols in `RiskConfig.symbol_registry` (default XAUUSD,
  EURUSD, GBPUSD, USDJPY, USDCHF with their USD betas) may trade or appear in the open book.
  Broker aliases (`EURUSDm`, `EURUSD.r`, …) must be registered explicitly with their beta; any
  unregistered symbol or mismatched `usd_beta` is rejected as `INVALID_INPUT`, so fake betas can
  never be used to "net" exposure away.
- **Exposure uses live equity:** open positions store *cash* risk (`OpenPosition.risk_amount`);
  their % is always recomputed as `risk_amount / current_equity × 100`, so caps tighten as
  equity falls (a stale entry-time % is never used).
- **Net correlated USD exposure ≤ 1.5 %** of current equity across all open positions.
  - Signed exposure per position = `direction × usd_beta × risk_amount / equity × 100`.
  - `usd_beta` of a LONG: XAUUSD / EURUSD / GBPUSD = `-1` (short USD); USDJPY / USDCHF = `+1`
    (long USD). Offsetting USD trades net against each other.
  - A trade is rejected if `|net exposure after the trade| > 1.5 %`.
- **Gross open risk ≤ 3.0 %** of current equity: the *unsigned* sum of every open trade's live
  risk % plus the new trade. Enforced even when net USD exposure is hedged to 0 % — offsetting pairs
  still stack real loss potential (gaps, decorrelation, slippage). Rejected as `GROSS_RISK_CAP`.
- **All-in risk (commission included):**
  `risk_per_lot = sl_distance / pip_size × pip_value_per_lot + commission_per_lot`
  (round-turn commission, account currency per 1.0 lot). Realised risk = SL loss + commission
  and must never exceed the risk budget or the 1.0 % base cap.
- **USD-base pairs (USDJPY, USDCHF; `usd_beta = +1`):** the USD value of a pip is
  `pip / price`, so it is valued conservatively at the stop:
  `sl_pip_value = max(pip_value_per_lot, pip_value_per_lot × entry / sl)`, and
  `risk_per_lot` uses `sl_pip_value`. A long USDJPY stop-out can never exceed the USD budget.

### 3. Kill-switches and throttles
- **Daily loss kill-switch:** halt new trades when daily P&L ≤ **-2.0 %** of the day's start equity.
- **Consecutive-loss pause:** halt new trades after **3** consecutive losses.
- **Peak-to-trough drawdown auto-throttle** (on current equity vs. high-water mark):
  | Drawdown | Risk multiplier |
  |----------|-----------------|
  | `< 3 %`  | 1.0× |
  | `≥ 3 %`  | 0.5× |
  | `≥ 5 %`  | 0.25× |
  | `≥ 8 %`  | **0.0× — HALT and demote to Paper Mode** |
- **The 8 % halt is unstoppable:** the effective high-water mark is
  `max(peak_equity, equity, daily_start_equity)` (a stale peak can never hide an intraday
  drawdown), and the drawdown / daily-loss / consecutive-loss checks run **before** the signal is
  parsed — a corrupted signal can never turn `DRAWDOWN_HALT` (`demote_to_paper=True`) into a
  plain `INVALID_INPUT`.

### 4. Microstructure
- **Spread guard:** abort any trade if `live_spread / sl_distance > 0.12` (12 %).
- **News / rollover blackout:** no new trades while `is_news_blackout` is set.
- **Executable quote contract:** `TradeSignal.entry_price` MUST be the executable price — the
  **Ask for a BUY**, the **Bid for a SELL**. Use `TradeSignal.from_bid_ask(...)`, which sets it
  and computes `live_spread = ask - bid` with exact decimal subtraction.
- **Tick grid:** `TradeSignal.tick_size` (e.g. 0.05 on some gold feeds) is used for entry
  validation and SL/TP/partial rounding; if `None` it defaults to `10 ** -price_decimals`.

### 5. Order construction (every approved order)
- **Mandatory broker-side hard SL and hard TP** attached to the order itself (never "mental" or
  client-side-only stops).
- **Triple-Barrier exit:** upper (TP) + lower (SL) + **vertical time barrier**, default
  **240 minutes** from entry (`vertical_exit_utc`; Stage 2.1+/Stage 3 H1 research uses 24 h).
  The vertical exit closes at the **first executable bar at or after the deadline** (at that
  bar's open, on the exit side of the quote). Across weekends, holidays or data gaps this can
  extend the wall-clock hold time well beyond the nominal barrier (e.g. a Friday entry with a
  24 h deadline exits at the Sunday/Monday reopen); purge horizons must use the realised
  `exit_time`, never `entry_time + barrier`.
- **1:1 partial booking (`partial_mode = "SPLIT_50"`):** at `+1R` (`partial_50_price`) close
  `partial_close_lots = floor(lots × 0.5)` to `lot_step`; the remainder (≥ the partial) runs to
  TP / SL / time barrier.
- **Min-lot `BREAKEVEN_ONLY`:** if the position is at a size whose 50 % is below `min_lot`
  (e.g. 0.01 lots), and `RiskConfig.allow_breakeven_only_at_min_lot` is True (default), the trade
  is approved with `partial_close_lots = 0.0` and `partial_mode = "BREAKEVEN_ONLY"`: at `+1R` the
  execution layer **moves the hard SL to breakeven** instead of partial-closing. With the flag
  False, such trades are rejected (`PARTIAL_SPLIT_IMPOSSIBLE`).
- **Lot sizing rounds DOWN** (floor) to the broker `lot_step`, bounded by `min_lot` and
  `max_lot`. Risk is never rounded up. SL prices are rounded *away* from entry and the size is
  computed on the final rounded SL distance, so realised risk ≤ budget.
- **Barriers must be valid prices:** SL, partial and TP must all be `> 0`, and every float in the
  ticket must be finite (no `inf` from overflow); otherwise the trade is rejected
  (`INVALID_INPUT`).
- **Account modes** (`RiskConfig.for_account_mode`):
  | Mode | lot_step | min_lot | max_lot | Units |
  |------|----------|---------|---------|-------|
  | `STANDARD` | 0.01 | 0.01 | 10.0 | equity & pip value in account currency |
  | `CENT` | 0.01 | 0.01 | 50.0 | equity & `pip_value_per_lot` in USC (cents) |
  | `UNITS` | 1 | 1 | 1,000,000 | size in raw units; pip value per 1 unit |

### 6. Anti-leakage (all ML / research / backtest code)
- **Purged Walk-Forward Validation is mandatory** (purging + embargo around each test fold,
  sized to the label horizon, e.g. the 240-min vertical barrier). No plain K-fold, no shuffled
  splits on time series.
- **Never peek at future bars.** Every feature at time `t` must be computable from data with
  timestamp `≤ t` (bar *close* known only after the bar ends). No centred windows, no
  full-sample normalisation/fitting, no look-ahead in labels beyond the declared barrier horizon.
- Scalers, encoders, feature selectors, and hyper-parameters are fit **inside** each training
  fold only.
- **Probability calibration is forward-only inside the training fold:** each inner validation
  block is scored only by a model trained on strictly *earlier* rows with
  `exit_time < block_start − embargo` — never on later blocks (no bidirectional inner CV).

## Engineering rules
- Python ≥ 3.12, strict type hints (`mypy --strict` clean), no `Any` leaking into risk math.
- Risk/price arithmetic uses `decimal.Decimal` built from `str(float)`; never compare money with
  raw float equality. All risk Decimal math runs in an **isolated 28-digit context**
  (`localcontext`), so a caller's ambient `decimal` settings (e.g. `prec=4`) can never distort
  sizing or bypass a cap. Never cast a `Decimal` probability through `float`.
- Reject NaN / ±inf / non-positive equity, ATR, pip size, pip value; probabilities outside `[0, 1]`.
- Pure functions in `src/risk/`: no I/O, no global mutable state, time is injected (`now_utc`).
- Every new guardrail ships with unit tests in `tests/`; `pytest -v` must be 100 % green before merge.
- Never weaken a test to make it pass; fix the code.

## Stage 4: operational paper daemon (`src/macro/`, `src/execution/`)
- **Frozen artifact** (`src/ml/model_store.py`): the exact Stage 3 recipe (`LGBM_REG`, forward-only
  monotone Platt, payoff stats) fit on isolated `gold_pullback` labels with
  `exit_time < as_of - 24h` (no `END_OF_DATA` labels), saved as `model.joblib` + `manifest.json`
  in an immutable, content-addressed `{model_id}_{sha256[:12]}` directory published by one atomic
  rename from a temp sibling (an existing directory is never overwritten; a byte-identical
  re-train re-uses it only after re-verification). `load_artifact(..., expected_sha256=)` checks
  the raw bytes against the manifest AND the trusted (registry) digest before `joblib.load`.
  Training bars come from `load_h1_until`, which keeps only COMPLETE hours (4-of-4 M15 bars),
  the same rule as the live feed (`complete_hours_h1`).
  `schema_version`, `model_id`, `data_cutoff_utc` and `feature_columns` are embedded INSIDE the
  payload; `load_artifact` reads the file once, verifies the SHA-256 of those bytes, unpickles
  from `BytesIO`, and requires the manifest to equal the embedded values. Prediction fails closed
  to `meta_prob_eq = 0.0` on any missing / non-finite feature. The broker never scores a signal
  bar `<= data_cutoff_utc` (`ARTIFACT_CUTOFF_CONFLICT`); replays use a point-in-time artifact.
- **News guard** (`src/macro/news_guard.py`): pure and offline. Rollover `21:00–23:00` UTC and
  `±45 min` around `FOMC` / `NFP` / `CPI` / `CORE_PCE` from `config/macro_calendar_usd.json`.
  Missing calendar, or the bar time OR the live wall clock outside `[valid_from_utc,
  valid_through_utc]` ⇒ `CALENDAR_EXPIRED_OR_MISSING`; unreadable / malformed / empty
  (`"events": []`) ⇒ `CALENDAR_EMPTY_OR_INVALID`. Both are blackouts (they gate entries only).
  Extend the calendar (from BLS / BEA / Fed official schedules) before `valid_through_utc`.
- **State** (`src/execution/state.py`): stdlib SQLite, WAL, one `BEGIN IMMEDIATE` transaction per
  bar; re-processing a bar `<= last_processed_bar_utc` is a strict no-op. `open_positions.symbol`
  is UNIQUE. `halt_latched` can only be set, never cleared by code. `commit_bar` never writes the
  operator flags and re-reads them under the write lock: a flag flipped mid-bar aborts the new
  entry (`CONCURRENT_OPERATOR_BLOCK`) while exits / equity still commit. `/kill` is timestamped
  (`kill_requested_at_utc`): flatten at the first bar open at/after it, or at the close of the
  bar it arrived in — never retroactively.
- **Paper broker** (`src/execution/paper_broker.py`): mirrors the certified engine (`FULL_FIXED`,
  TP 2.5R, 24 h barrier, fill at the next H1 bar's open, exit order open-gap SL → open-gap TP →
  time barrier → intrabar SL-first → TP; `daily_start` = prior UTC close mark; continuous 8 %
  latch, also checked at every opening mark while a position is open). Every entry goes through
  `TradeSignal.from_bid_ask` + `RiskFirewall.evaluate`. Gates before the firewall: `/kill`,
  8 % `halt_latched`, `/pause`, stale catch-up (live: fill bar older than wall clock − 90 min),
  missing artifact / EURUSD partner, artifact cutoff. Exits, stops, the 8 % latch and `/kill`
  need ONLY the XAUUSD feed. A test asserts trade-for-trade equality with `run_backtest`.
  `BrokerAdapter` (`src/execution/broker.py`) is the venue seam. `run-once` order: SQLite →
  Telegram poll → artifact verify → feeds → bars → alerts. The live feed keeps only hours with
  all four M15 bars (`:00 :15 :30 :45`).
- **Telegram** (`src/execution/telegram_bot.py`): env-only config (`AURA_TELEGRAM_BOT_TOKEN`,
  `AURA_TELEGRAM_CHAT_ID`, else `NullNotifier`); commands accepted ONLY in a private chat whose
  `chat.id` AND sender `from.id` equal that id. Each command and its update offset commit in one
  SQLite transaction (no replay after a crash). `/resume` clears `manual_paused` (and, Stage 5,
  `shadow_only_mode` when neither halt nor kill is set) — never `halt_latched` or
  `kill_switch_active`.

## Stage 5: safe champion–challenger self-improvement (frozen firewall + frozen recipe)
- **Frozen files (never edited by self-improvement):** `src/risk/firewall.py`,
  `src/strategy/gold_trend_pullback.py`, `src/ml/features.py`, `src/ml/meta_labeler.py`,
  `src/backtest/engine.py`. A Challenger is ONLY `model_store.train_and_save_artifact` on a newer
  data window (`LGBM_REG` + forward-only monotone Platt + payoff stats); every order still passes
  `RiskFirewall.evaluate` and the ML layer still only emits `meta_prob_eq`.
- **Counterfactual shadow tracker** (`src/execution/shadow_tracker.py`, table `shadow_signals`,
  `signal_bar_utc` UNIQUE): EVERY raw `gold_pullback` candidate (approved, ML-rejected,
  news / pause / overlap-blocked, or shadow-only) is registered at its signal bar
  (`PENDING_FILL`, with features + the champion's `meta_prob_eq` / `p_win`), filled at the next
  bar's open on an **isolated $10,000 STANDARD reference unit** (fresh portfolio, `meta_prob
  0.80`, no news flag, $7/lot, TP 2.5R, 24 h barrier → `OPEN`) and resolved with the certified
  exit order (open-gap SL → open-gap TP → vertical deadline → intrabar SL-first → TP →
  `RESOLVED`; `VOID` if no contiguous next bar / the reference ticket is refused). `net_r`,
  `mae_r`, `label_y` are bit-identical to an isolated `run_backtest` / `label_candidates` (tested).
  Shadow rows are upserted inside the same `commit_bar` `BEGIN IMMEDIATE` transaction, never move
  the paper book, and a `RESOLVED` / `VOID` row can never be rewritten.
- **Model registry** (`src/ml/registry.py`; tables `model_registry`, `promotion_audit_log`): one
  `CHAMPION` (partial UNIQUE index). Every artifact is verified with `load_artifact` (single-read
  SHA-256, schema 1) BEFORE the write lock; a registered artifact is always loaded with the
  registry's recorded SHA-256 as `expected_sha256` (mismatching bytes are never unpickled).
  `promote_challenger(..., expected_champion_id=, expected_sha256=)` re-reads the champion inside
  `BEGIN IMMEDIATE`: if it is no longer the evaluated one it raises `StaleChampionError`
  (`CONCURRENT_CHAMPION_CHANGED`) and writes nothing. It needs a strictly newer `data_cutoff_utc`
  and an unregistered `model_id`; it archives the champion, sets `previous_champion_id`, logs
  `PROMOTED` and clears the drift shield atomically. `rollback_to_previous_champion` restores only
  an `ARCHIVED` predecessor whose artifact still verifies against its registered SHA-256;
  otherwise it fails closed with no change. The registry never touches `halt_latched` /
  `kill_switch_active`. `commit_bar(..., expected_model_id=)` refuses an entry scored by a model
  that is no longer the registry `CHAMPION` (`CONCURRENT_MODEL_CHANGE`, bar re-run without the
  entry) and always syncs `account_state.model_id` to the active champion (never backward).
- **Challenger cycle** (`src/ml/challenger.py`, `run_challenger_cycle`; cadence 90 d or drift):
  `eval_start = as_of − eval_days` (default **60**). Train pool = isolated labels with
  `exit_time < eval_start − 24h` (complete-hour bars `< eval_start` only); eval window = RESOLVED
  shadow labels with `eval_start <= signal < as_of` whose exit bar closed by `as_of`. BEFORE any
  training, the Challenger cutoff `eval_start − 24h` must be strictly later than the Champion's
  `data_cutoff_utc`, else `NO_NEW_TRAINING_DATA` (no tie-by-construction). The Challenger is
  trained ONCE; **the exact evaluated artifact (bound by its SHA-256) is what gets promoted** —
  there is no second, unvalidated refit. A row counts toward the gates only if its logged feature
  vector is complete and finite AND both models produced a valid prediction (and it is after the
  Champion's cutoff); both models are compared on exactly that intersection (approved =
  `meta_prob_eq >= 0.62`). Hard 4-gate contract (`PromotionConfig`, may only be tightened; the
  floors `min_eval_signals >= 20` and `min_challenger_trades >= 5` are enforced in
  `__post_init__` and by the CLI): (1) `>= 20` scored rows and `>= 5` Challenger approvals — zero
  approvals = `CHALLENGER_NO_SKILL_COLLAPSE`; (2) Challenger artifact verifies and its cutoff is
  strictly newer than the Champion's; (3) Brier `<= champion + 0.005` and approved `AvgR >=
  champion AvgR` with `AvgR > 0`; (4) 5,000-path MAE-aware MC (block 3, seed 42) `P(8 % halt) <=
  1.0 %`. All pass (and not dry run) ⇒ promote that artifact atomically against the evaluated
  champion; else log `REJECTED` with every failed gate. `--dry-run` trains in a
  `TemporaryDirectory` (removed before returning) and opens SQLite READ-ONLY (`mode=ro`): zero
  files, zero rows, no cadence marker; an empty registry uses `--artifact` as an in-memory,
  verified baseline (never registered).
- **Drift auto-shield** (`account_state.shadow_only_mode` / `shadow_only_reason`): with
  `PaperBroker(drift_auto_shield=True)` (the daemon), the Stage 4 watchdog rule — last 10 closed
  trades since the shield's last reset average `< −0.35R`, or drawdown since that reset `> 5 %` —
  latches `shadow_only_mode` inside `commit_bar` (only if `shield_epoch` is unchanged) and emits
  `DRIFT_SHADOW_ONLY`. New entries are refused (`SHADOW_ONLY_DRIFT_GUARD`, also re-checked under
  the write lock); exits, stops, `/kill`, the 8 % latch and shadow tracking keep running. Cleared
  only by a promotion or an authorised `/resume` without halt / kill (`reset_drift_shield`: epoch
  +1, shield peak = last mark, new trade window). The shield is OFF by default so research
  replays keep exact engine parity.
- **Concurrency & isolation (Stage 5.1):** whenever a position would still be open after a bar,
  `commit_bar` re-reads `kill_switch_active` / `kill_requested_at_utc` under the write lock; a
  `/kill` committed mid-evaluation that requires flattening on THIS bar aborts the commit (no
  `last_processed_bar_utc` advance) and the broker re-runs the bar from fresh state, flattening
  on the exact bar (up to 3 attempts; a still-contended bar stops processing, never skipped).
  `run-once`'s auto-retrain (due check, attempt marker, training, promotion, alerts) runs AFTER
  the bar commit inside one `try/except Exception` and a `--retrain-timeout-seconds` (default 120)
  SIGALRM deadline (`RETRAIN_TIMEOUT` / `RETRAIN_FAILED` are logged; `run-once` still exits 0).
- **Telegram** `/model` (champion id, cutoff, SHA prefix, shield state, resolved shadow count,
  last audit decision) and `/rollback` (`TELEGRAM_ROLLBACK`; refused cleanly if none / tampered)
  use the same private-chat-only auth and the single command + offset transaction.

## Layout
```
src/
  risk/firewall.py   # deterministic RiskFirewall (the gate)
  data/              # market data ingestion (no look-ahead); Dukascopy Bid+Ask M15 loader
  strategy/          # setup detection (symbolic, strictly causal: bars <= t, act at t+1 open)
  backtest/          # zero-leakage Bid/Ask engine; every entry goes through RiskFirewall
  ml/                # meta-labelling models -> meta_prob only; model_store.py = frozen artifact
                     # registry.py (champion/challenger), challenger.py (4-gate promotion)
  execution/         # broker.py (BrokerAdapter protocol), paper_broker.py, state.py (SQLite),
                     # telegram_bot.py, feeds.py (closed-H1 bar feeds); honour tickets verbatim
                     # shadow_tracker.py (counterfactual labels on a $10k reference unit)
  macro/             # news_guard.py: deterministic calendar/rollover -> is_news_blackout
config/              # macro_calendar_usd.json (versioned, valid_through_utc)
tests/
scripts/             # entry points: run_stage2_baseline.py, ..., run_paper_daemon.py
data/                # git-ignored: raw/, backtests/, models/ (artifacts; models/challengers/),
                     # paper/ (live SQLite), replay/ (scratch replay DBs; replay/self_improve/),
                     # live/ (fresh Dukascopy window)
```

## Commands
```bash
/opt/homebrew/bin/python3.12 -m venv .venv
.venv/bin/pip install -e ".[dev]"
.venv/bin/pytest -v
.venv/bin/python scripts/run_paper_daemon.py train-artifact     # frozen XAUUSD artifact
.venv/bin/python scripts/run_paper_daemon.py replay --days 90   # SQLite PaperBroker replay
.venv/bin/python scripts/run_paper_daemon.py run-once           # launchd hourly (e.g. :05)
.venv/bin/python scripts/run_paper_daemon.py shadow-status      # champion, shield, shadow counts
.venv/bin/python scripts/run_paper_daemon.py check-retrain --dry-run   # Champion vs Challenger
.venv/bin/python scripts/run_paper_daemon.py simulate-self-improve     # 2025 -> now, quarterly
```
`lightgbm` on Apple Silicon needs Homebrew `libomp` (keg-only at `/opt/homebrew/opt/libomp`).
