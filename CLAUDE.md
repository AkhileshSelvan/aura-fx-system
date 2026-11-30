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

## NON-NEGOTIABLE INVARIANTS

These are hard-coded as `HARD_*` constants in `src/risk/firewall.py`. `RiskConfig` may only be
configured **tighter** than these limits — any looser value raises `ValueError` at construction.
No PR, agent, config file, CLI flag, or "temporary override" may relax them.

### 1. Position structure
- **ZERO Martingale.** Position size must never increase after a loss. Losses can only *reduce*
  or *pause* risk.
- **ZERO grid / averaging.** No adding to, averaging into, or layering a position.
- **Max 1 open trade per symbol** (either direction — no same-symbol hedging either).

### 2. Risk per trade and correlated exposure
- **Base risk ≤ 1.0 % of equity per trade.** Confidence scaling and drawdown throttling only ever
  multiply this *down* (multiplier ∈ `[0, 1]`).
- **Deterministic confidence scaling:** `meta_prob` maps linearly from `0.6×` (at the floor) to
  `1.0×` (at `meta_prob_full_size`, default 0.80), clamped — **never above 1.0×**.
- **AI meta-probability floor: 0.62.** Below it, no trade. The floor may be raised, never lowered.
- **Net correlated USD exposure ≤ 1.5 %** of equity across all open positions in
  XAUUSD, EURUSD, GBPUSD, USDJPY, USDCHF.
  - Signed exposure per position = `direction × usd_beta × risk_pct`.
  - `usd_beta` of a LONG: XAUUSD / EURUSD / GBPUSD = `-1` (short USD); USDJPY / USDCHF = `+1`
    (long USD). Offsetting USD trades net against each other.
  - A trade is rejected if `|net exposure after the trade| > 1.5 %`.
- **Gross open risk ≤ 3.0 %** of equity: the *unsigned* sum of every open trade's `risk_pct`
  plus the new trade. Enforced even when net USD exposure is hedged to 0 % — offsetting pairs
  still stack real loss potential (gaps, decorrelation, slippage). Rejected as `GROSS_RISK_CAP`.
- **All-in risk (commission included):**
  `risk_per_lot = sl_distance / pip_size × pip_value_per_lot + commission_per_lot`
  (round-turn commission, account currency per 1.0 lot). Realised risk = SL loss + commission
  and must never exceed the risk budget or the 1.0 % base cap.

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

### 4. Microstructure
- **Spread guard:** abort any trade if `live_spread / sl_distance > 0.12` (12 %).
- **News / rollover blackout:** no new trades while `is_news_blackout` is set.

### 5. Order construction (every approved order)
- **Mandatory broker-side hard SL and hard TP** attached to the order itself (never "mental" or
  client-side-only stops).
- **Triple-Barrier exit:** upper (TP) + lower (SL) + **vertical time barrier**, default
  **240 minutes** from entry (`vertical_exit_utc`).
- **1:1 partial booking:** close **50 %** at `+1R` (`partial_50_price`, `partial_mode = "SPLIT_50"`).
- **Min-lot `BREAKEVEN_ONLY`:** if the position is at a size whose 50 % is below `min_lot`
  (e.g. 0.01 lots), and `RiskConfig.allow_breakeven_only_at_min_lot` is True (default), the trade
  is approved with `partial_close_lots = 0.0` and `partial_mode = "BREAKEVEN_ONLY"`: at `+1R` the
  execution layer **moves the hard SL to breakeven** instead of partial-closing. With the flag
  False, such trades are rejected (`PARTIAL_SPLIT_IMPOSSIBLE`).
- **Lot sizing rounds DOWN** (floor) to the broker `lot_step`, bounded by `min_lot` and
  `max_lot`. Risk is never rounded up. SL prices are rounded *away* from entry and the size is
  computed on the final rounded SL distance, so realised risk ≤ budget.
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

## Engineering rules
- Python ≥ 3.12, strict type hints (`mypy --strict` clean), no `Any` leaking into risk math.
- Risk/price arithmetic uses `decimal.Decimal` built from `str(float)`; never compare money with
  raw float equality.
- Reject NaN / ±inf / non-positive equity, ATR, pip size, pip value; probabilities outside `[0, 1]`.
- Pure functions in `src/risk/`: no I/O, no global mutable state, time is injected (`now_utc`).
- Every new guardrail ships with unit tests in `tests/`; `pytest -v` must be 100 % green before merge.
- Never weaken a test to make it pass; fix the code.

## Layout
```
src/
  risk/firewall.py   # deterministic RiskFirewall (the gate)
  data/              # market data ingestion (no look-ahead)
  strategy/          # setup detection (symbolic)
  ml/                # meta-labelling models -> meta_prob only
  execution/         # broker adapters (must honour RiskDecision.ticket verbatim)
  macro/             # macro / news calendar -> is_news_blackout
tests/
```

## Commands
```bash
/opt/homebrew/bin/python3.12 -m venv .venv
.venv/bin/pip install -e ".[dev]"
.venv/bin/pytest -v
```
`lightgbm` on Apple Silicon needs Homebrew `libomp` (keg-only at `/opt/homebrew/opt/libomp`).
