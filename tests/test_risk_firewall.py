"""Unit tests for the deterministic RiskFirewall.

Reference instruments (all numbers hand-computed, see each test):

* XAUUSD: pip_size 0.1, $10/pip/lot  -> $100 per $1 move per lot.
          ATR 10.0 * 1.5 = 15.00 SL distance -> $1,500 risk per lot.
* EURUSD: pip_size 0.0001, $10/pip/lot. ATR 0.00100 * 1.5 = 15 pips -> $150 risk per lot.
* USDJPY: pip_size 0.01, $6.50/pip/lot. ATR 0.200 * 1.5 = 30 pips -> $195 risk per lot.
"""

from __future__ import annotations

import math
from dataclasses import replace
from datetime import UTC, datetime, timedelta, timezone
from decimal import Decimal, localcontext
from typing import Any

import pytest

from src.risk.firewall import (
    AccountMode,
    OpenPosition,
    PortfolioState,
    RejectCode,
    RiskConfig,
    RiskDecision,
    RiskFirewall,
    TradeSignal,
)

NOW = datetime(2026, 11, 30, 13, 0, tzinfo=UTC)


# --------------------------------------------------------------------------------------------
# Builders
# --------------------------------------------------------------------------------------------
def xau_long(**overrides: Any) -> TradeSignal:
    sig = TradeSignal(
        symbol="XAUUSD",
        direction=1,
        entry_price=2350.50,
        atr_14=10.0,
        live_spread=0.30,
        pip_value_per_lot=10.0,
        meta_prob=0.80,
        usd_beta=-1,
        is_news_blackout=False,
        price_decimals=2,
        pip_size=0.1,
    )
    return replace(sig, **overrides)


def eur_short(**overrides: Any) -> TradeSignal:
    sig = TradeSignal(
        symbol="EURUSD",
        direction=-1,
        entry_price=1.08500,
        atr_14=0.00100,
        live_spread=0.00012,
        pip_value_per_lot=10.0,
        meta_prob=0.71,
        usd_beta=-1,
        is_news_blackout=False,
        price_decimals=5,
        pip_size=0.0001,
    )
    return replace(sig, **overrides)


def eur_long(**overrides: Any) -> TradeSignal:
    return eur_short(direction=1, meta_prob=0.80, **overrides)


def usdjpy(direction: int = 1, **overrides: Any) -> TradeSignal:
    sig = TradeSignal(
        symbol="USDJPY",
        direction=direction,
        entry_price=150.000,
        atr_14=0.200,
        live_spread=0.015,
        pip_value_per_lot=6.50,
        meta_prob=0.80,
        usd_beta=1,
        is_news_blackout=False,
        price_decimals=3,
        pip_size=0.01,
    )
    return replace(sig, **overrides)


def flat_book(equity: float = 100_000.0, **overrides: Any) -> PortfolioState:
    state = PortfolioState(
        equity=equity,
        peak_equity=equity,
        daily_start_equity=equity,
        consecutive_losses=0,
        open_positions=(),
    )
    return replace(state, **overrides)


@pytest.fixture
def fw() -> RiskFirewall:
    return RiskFirewall()


def assert_rejected(decision: RiskDecision, code: RejectCode) -> None:
    assert decision.approved is False, decision.reason
    assert decision.ticket is None
    assert decision.code is code, decision.reason
    assert decision.reason.startswith(code.value + ":"), decision.reason


def approved_ticket(decision: RiskDecision) -> dict[str, Any]:
    assert decision.approved is True, decision.reason
    assert decision.code is RejectCode.APPROVED
    assert decision.ticket is not None
    return decision.ticket


# --------------------------------------------------------------------------------------------
# Sizing accuracy
# --------------------------------------------------------------------------------------------
class TestSizing:
    def test_xauusd_long_exact_lots_sl_tp(self, fw: RiskFirewall) -> None:
        # budget = 100,000 * 1.0% * 1.0x conf * 1.0x dd = $1,000
        # risk/lot = 15.00 / 0.1 * 10 = $1,500 -> raw 0.6667 lots -> FLOOR 0.66 (not 0.67)
        t = approved_ticket(fw.evaluate(xau_long(), flat_book(), now_utc=NOW))
        assert t["symbol"] == "XAUUSD"
        assert t["side"] == "BUY"
        assert t["direction"] == 1
        assert t["lots"] == 0.66
        assert t["entry_price"] == 2350.50
        assert t["broker_hard_sl"] == 2335.50  # entry - 1.5 * ATR
        assert t["partial_50_price"] == 2365.50  # entry + 1R  (1:1)
        assert t["broker_hard_tp"] == 2380.50  # entry + 2R
        assert t["partial_close_lots"] == 0.33  # 50% of 0.66
        assert t["sl_distance"] == 15.0
        assert t["confidence_scale"] == 1.0
        assert t["drawdown_scale"] == 1.0
        assert t["risk_budget"] == 1000.0
        assert t["risk_amount"] == 990.0  # 0.66 * 1,500 -> rounded DOWN from budget
        assert t["risk_pct"] == pytest.approx(0.99)
        assert t["vertical_exit_utc"] == NOW + timedelta(minutes=240)
        assert t["spread_to_sl_ratio"] == pytest.approx(0.02)

    def test_eurusd_short_exact_lots_sl_tp(self, fw: RiskFirewall) -> None:
        # conf: 0.6 + 0.4 * (0.71 - 0.62) / (0.80 - 0.62) = 0.8x -> budget $800
        # risk/lot = 0.00150 / 0.0001 * 10 = $150 -> raw 5.3333 -> FLOOR 5.33
        t = approved_ticket(fw.evaluate(eur_short(), flat_book(), now_utc=NOW))
        assert t["side"] == "SELL"
        assert t["direction"] == -1
        assert t["confidence_scale"] == pytest.approx(0.8)
        assert t["risk_budget"] == pytest.approx(800.0)
        assert t["lots"] == 5.33
        assert t["broker_hard_sl"] == 1.08650  # entry + 15 pips (above, short)
        assert t["partial_50_price"] == 1.08350  # entry - 1R
        assert t["broker_hard_tp"] == 1.08200  # entry - 2R
        assert t["partial_close_lots"] == 2.66  # floor(5.33 * 0.5 = 2.665)
        assert t["risk_amount"] == pytest.approx(799.5)
        assert t["risk_pct"] == pytest.approx(0.7995)
        assert t["vertical_exit_utc"] == NOW + timedelta(minutes=240)

    def test_lots_always_floor_never_round_up_risk(self, fw: RiskFirewall) -> None:
        # equity 133,333 -> budget 1,333.33 -> raw 0.888886 lots -> 0.88 (nearest would be 0.89)
        t = approved_ticket(fw.evaluate(xau_long(), flat_book(133_333.0), now_utc=NOW))
        assert t["lots"] == 0.88
        assert t["risk_amount"] <= t["risk_budget"]
        assert t["risk_pct"] <= 1.0

    def test_sl_rounded_away_from_entry_and_size_on_final_distance(self, fw: RiskFirewall) -> None:
        # ATR 10.003 * 1.5 = 15.0045 -> long SL 2335.4955 rounds DOWN to 2335.49 (wider stop),
        # final distance 15.01 -> risk/lot 1,501 -> 1,000 / 1,501 = 0.6662 -> 0.66
        t = approved_ticket(fw.evaluate(xau_long(atr_14=10.003), flat_book(), now_utc=NOW))
        assert t["broker_hard_sl"] == 2335.49
        assert t["sl_distance"] == pytest.approx(15.01)
        assert t["partial_50_price"] == 2365.51
        assert t["broker_hard_tp"] == 2380.52
        assert t["lots"] == 0.66
        assert t["risk_amount"] == pytest.approx(990.66)
        assert t["risk_amount"] <= t["risk_budget"]

    def test_confidence_scale_bounded_between_0_6x_and_1_0x(self, fw: RiskFirewall) -> None:
        assert fw.confidence_scale(0.62) == Decimal("0.6")
        assert fw.confidence_scale(0.71) == Decimal("0.8")
        assert fw.confidence_scale(0.80) == Decimal("1.0")
        assert fw.confidence_scale(0.99) == Decimal("1.0")  # clamped, never > 1.0x
        assert fw.confidence_scale(1.0) == Decimal("1.0")
        assert fw.confidence_scale(0.61) == Decimal("0")
        # Very confident model still cannot exceed base risk.
        t = approved_ticket(fw.evaluate(xau_long(meta_prob=0.99), flat_book(), now_utc=NOW))
        assert t["lots"] == 0.66
        assert t["risk_budget"] == 1000.0

    def test_max_lot_cap(self, fw: RiskFirewall) -> None:
        # equity 100M -> budget $1M -> 666.66 lots -> capped at broker max 50.0
        t = approved_ticket(fw.evaluate(xau_long(), flat_book(100_000_000.0), now_utc=NOW))
        assert t["lots"] == 50.0
        assert t["partial_close_lots"] == 25.0
        assert t["risk_amount"] == 75_000.0

    def test_losses_never_increase_size_anti_martingale(self, fw: RiskFirewall) -> None:
        base = approved_ticket(fw.evaluate(xau_long(), flat_book(), now_utc=NOW))
        after_losses = approved_ticket(
            fw.evaluate(xau_long(), flat_book(consecutive_losses=2), now_utc=NOW)
        )
        assert after_losses["lots"] == base["lots"]

    def test_deterministic(self, fw: RiskFirewall) -> None:
        a = fw.evaluate(eur_short(), flat_book(), now_utc=NOW)
        b = fw.evaluate(eur_short(), flat_book(), now_utc=NOW)
        assert a == b


# --------------------------------------------------------------------------------------------
# Individual guardrails
# --------------------------------------------------------------------------------------------
class TestGuardrails:
    def test_news_rollover_blackout_blocks(self, fw: RiskFirewall) -> None:
        d = fw.evaluate(xau_long(is_news_blackout=True), flat_book(), now_utc=NOW)
        assert_rejected(d, RejectCode.NEWS_BLACKOUT)

    def test_daily_loss_limit_blocks_at_minus_2pct(self, fw: RiskFirewall) -> None:
        state = flat_book(98_000.0, peak_equity=100_000.0, daily_start_equity=100_000.0)
        assert_rejected(fw.evaluate(xau_long(), state, now_utc=NOW), RejectCode.DAILY_LOSS_LIMIT)

    def test_daily_loss_beyond_limit_blocks(self, fw: RiskFirewall) -> None:
        state = flat_book(97_500.0, peak_equity=100_000.0, daily_start_equity=100_000.0)
        assert_rejected(fw.evaluate(xau_long(), state, now_utc=NOW), RejectCode.DAILY_LOSS_LIMIT)

    def test_daily_loss_just_inside_limit_allowed(self, fw: RiskFirewall) -> None:
        state = flat_book(98_010.0, peak_equity=100_000.0, daily_start_equity=100_000.0)
        approved_ticket(fw.evaluate(xau_long(), state, now_utc=NOW))

    def test_consecutive_loss_limit_blocks_at_3(self, fw: RiskFirewall) -> None:
        d = fw.evaluate(xau_long(), flat_book(consecutive_losses=3), now_utc=NOW)
        assert_rejected(d, RejectCode.CONSECUTIVE_LOSS_PAUSE)
        d = fw.evaluate(xau_long(), flat_book(consecutive_losses=7), now_utc=NOW)
        assert_rejected(d, RejectCode.CONSECUTIVE_LOSS_PAUSE)

    def test_two_consecutive_losses_allowed(self, fw: RiskFirewall) -> None:
        approved_ticket(fw.evaluate(xau_long(), flat_book(consecutive_losses=2), now_utc=NOW))

    @pytest.mark.parametrize("existing_direction", [1, -1])
    def test_anti_grid_second_trade_same_symbol_blocked(
        self, fw: RiskFirewall, existing_direction: int
    ) -> None:
        book = flat_book(
            open_positions=(OpenPosition("XAUUSD", existing_direction, -1, 500.0),),
        )
        d = fw.evaluate(xau_long(), book, now_utc=NOW)
        assert_rejected(d, RejectCode.SYMBOL_ALREADY_OPEN)

    def test_anti_grid_after_own_approval(self, fw: RiskFirewall) -> None:
        first = approved_ticket(fw.evaluate(xau_long(), flat_book(), now_utc=NOW))
        book = flat_book(open_positions=(OpenPosition.from_ticket(first),))
        # Even a "better" entry / higher conviction cannot add to the position.
        d = fw.evaluate(xau_long(entry_price=2340.00, meta_prob=0.95), book, now_utc=NOW)
        assert_rejected(d, RejectCode.SYMBOL_ALREADY_OPEN)

    def test_meta_prob_below_floor_blocked(self, fw: RiskFirewall) -> None:
        d = fw.evaluate(xau_long(meta_prob=0.61), flat_book(), now_utc=NOW)
        assert_rejected(d, RejectCode.META_PROB_BELOW_FLOOR)
        d = fw.evaluate(xau_long(meta_prob=0.6199), flat_book(), now_utc=NOW)
        assert_rejected(d, RejectCode.META_PROB_BELOW_FLOOR)

    def test_meta_prob_at_floor_trades_at_0_6x(self, fw: RiskFirewall) -> None:
        # budget = 1,000 * 0.6 = 600 -> 600 / 1,500 = 0.40 lots
        t = approved_ticket(fw.evaluate(xau_long(meta_prob=0.62), flat_book(), now_utc=NOW))
        assert t["confidence_scale"] == pytest.approx(0.6)
        assert t["lots"] == 0.40

    def test_wide_spread_blocked(self, fw: RiskFirewall) -> None:
        # 0.00020 / 0.00150 = 13.3% > 12%
        d = fw.evaluate(eur_short(live_spread=0.00020), flat_book(), now_utc=NOW)
        assert_rejected(d, RejectCode.SPREAD_TOO_WIDE)
        # XAU: 1.90 / 15.00 = 12.67% > 12%
        d = fw.evaluate(xau_long(live_spread=1.90), flat_book(), now_utc=NOW)
        assert_rejected(d, RejectCode.SPREAD_TOO_WIDE)

    def test_spread_exactly_12pct_allowed(self, fw: RiskFirewall) -> None:
        # 0.00018 / 0.00150 = 0.12 exactly -> not "> 0.12"
        t = approved_ticket(fw.evaluate(eur_short(live_spread=0.00018), flat_book(), now_utc=NOW))
        assert t["spread_to_sl_ratio"] == pytest.approx(0.12)


# --------------------------------------------------------------------------------------------
# Drawdown throttle
# --------------------------------------------------------------------------------------------
class TestDrawdownThrottle:
    @pytest.mark.parametrize(
        ("equity", "dd_pct", "dd_scale", "expected_lots"),
        [
            # budget = equity * 1% * scale; risk/lot = 1,500
            (100_000.0, 0.0, 1.0, 0.66),  # 1,000.00 / 1,500 = 0.6667 -> 0.66
            (96_500.0, 3.5, 0.5, 0.32),  # 482.50 / 1,500 = 0.3217 -> 0.32
            (94_500.0, 5.5, 0.25, 0.15),  # 236.25 / 1,500 = 0.1575 -> 0.15
        ],
    )
    def test_throttle_tiers(
        self,
        fw: RiskFirewall,
        equity: float,
        dd_pct: float,
        dd_scale: float,
        expected_lots: float,
    ) -> None:
        state = flat_book(equity, peak_equity=100_000.0, daily_start_equity=equity)
        t = approved_ticket(fw.evaluate(xau_long(), state, now_utc=NOW))
        assert t["drawdown_pct"] == pytest.approx(dd_pct)
        assert t["drawdown_scale"] == dd_scale
        assert t["lots"] == expected_lots

    @pytest.mark.parametrize("equity", [92_000.0, 90_000.0])
    def test_hard_halt_at_8pct_demotes_to_paper(self, fw: RiskFirewall, equity: float) -> None:
        state = flat_book(equity, peak_equity=100_000.0, daily_start_equity=equity)
        d = fw.evaluate(xau_long(), state, now_utc=NOW)
        assert_rejected(d, RejectCode.DRAWDOWN_HALT)
        assert d.demote_to_paper is True
        assert "PAPER" in d.reason

    def test_tier_boundaries(self, fw: RiskFirewall) -> None:
        assert fw.drawdown_scale(Decimal("2.99")) == Decimal("1")
        assert fw.drawdown_scale(Decimal("3.0")) == Decimal("0.5")
        assert fw.drawdown_scale(Decimal("4.99")) == Decimal("0.5")
        assert fw.drawdown_scale(Decimal("5.0")) == Decimal("0.25")
        assert fw.drawdown_scale(Decimal("7.99")) == Decimal("0.25")
        assert fw.drawdown_scale(Decimal("8.0")) == Decimal("0")

    def test_stale_peak_below_equity_means_no_drawdown(self, fw: RiskFirewall) -> None:
        state = flat_book(101_000.0, peak_equity=100_000.0)
        t = approved_ticket(fw.evaluate(xau_long(), state, now_utc=NOW))
        assert t["drawdown_pct"] == 0.0
        assert t["drawdown_scale"] == 1.0


# --------------------------------------------------------------------------------------------
# Correlated USD exposure
# --------------------------------------------------------------------------------------------
class TestUsdExposure:
    XAU_LONG_1PCT = OpenPosition(symbol="XAUUSD", direction=1, usd_beta=-1, risk_amount=1000.0)

    def test_xau_long_plus_eur_long_blocked_at_1_5pct(self, fw: RiskFirewall) -> None:
        # XAU long = -1.000% USD; EUR long sized 6.66 lots * $150 = $999 = -0.999% USD
        # net -1.999% -> |net| > 1.5% -> BLOCK
        book = flat_book(open_positions=(self.XAU_LONG_1PCT,))
        d = fw.evaluate(eur_long(), book, now_utc=NOW)
        assert_rejected(d, RejectCode.USD_EXPOSURE_CAP)
        assert "-1.0000% -> -1.9990%" in d.reason

    def test_same_trade_without_correlated_book_is_approved(self, fw: RiskFirewall) -> None:
        t = approved_ticket(fw.evaluate(eur_long(), flat_book(), now_utc=NOW))
        assert t["lots"] == 6.66
        assert t["usd_exposure_pct"] == pytest.approx(-0.999)

    def test_xau_long_plus_usdjpy_short_also_short_usd_blocked(self, fw: RiskFirewall) -> None:
        # Selling USDJPY is short USD: -1.0 + (-1 * +1 * 0.9984) = -1.9984% -> BLOCK
        book = flat_book(open_positions=(self.XAU_LONG_1PCT,))
        d = fw.evaluate(usdjpy(direction=-1), book, now_utc=NOW)
        assert_rejected(d, RejectCode.USD_EXPOSURE_CAP)

    def test_offsetting_usd_trade_nets_exposure(self, fw: RiskFirewall) -> None:
        # USDJPY long, SL 149.700: pip value re-priced at the stop = 6.5 * 150 / 149.7
        # = 6.51303 -> risk/lot 195.3908 -> 1,000 / 195.39 = 5.118 -> 5.11 lots
        # -> $998.4469 = +0.998447% (long USD); net = -1.0 + 0.998447 = -0.001553% -> APPROVED
        book = flat_book(open_positions=(self.XAU_LONG_1PCT,))
        t = approved_ticket(fw.evaluate(usdjpy(direction=1), book, now_utc=NOW))
        assert t["lots"] == 5.11
        assert t["broker_hard_sl"] == 149.700
        assert t["broker_hard_tp"] == 150.600
        assert t["risk_amount"] == pytest.approx(998.4468937875751)
        assert t["usd_exposure_pct"] == pytest.approx(0.9984468937875751)
        assert t["net_usd_exposure_before_pct"] == pytest.approx(-1.0)
        assert t["net_usd_exposure_after_pct"] == pytest.approx(-0.0015531062124249)

    def test_hedge_frees_capacity_for_third_trade(self, fw: RiskFirewall) -> None:
        # Book: XAU long (-1.0) + USDJPY long (+0.998447) = -0.001553%
        # EUR long adds -0.999 -> net -1.000553% -> inside 1.5% -> APPROVED
        jpy = approved_ticket(
            fw.evaluate(usdjpy(), flat_book(open_positions=(self.XAU_LONG_1PCT,)), now_utc=NOW)
        )
        book = flat_book(open_positions=(self.XAU_LONG_1PCT, OpenPosition.from_ticket(jpy)))
        t = approved_ticket(fw.evaluate(eur_long(), book, now_utc=NOW))
        assert t["net_usd_exposure_before_pct"] == pytest.approx(-0.0015531062124249)
        assert t["net_usd_exposure_after_pct"] == pytest.approx(-1.0005531062124249)

    def test_net_usd_exposure_helper(self, fw: RiskFirewall) -> None:
        positions = [
            OpenPosition("XAUUSD", 1, -1, 1000.0),  # -1.0% of 100k
            OpenPosition("USDCHF", 1, 1, 500.0),  # +0.5%
            OpenPosition("GBPUSD", -1, -1, 250.0),  # +0.25% (short GBPUSD = long USD)
        ]
        assert fw.net_usd_exposure_pct(positions, 100_000.0) == Decimal("-0.25")
        # Same cash risk against half the equity doubles the live exposure.
        assert fw.net_usd_exposure_pct(positions, 50_000.0) == Decimal("-0.5")


# --------------------------------------------------------------------------------------------
# Corrupted / invalid inputs (fail closed, never raise)
# --------------------------------------------------------------------------------------------
class TestInvalidInputs:
    @pytest.mark.parametrize(
        "signal",
        [
            xau_long(atr_14=0.0),
            xau_long(atr_14=-1.0),
            xau_long(atr_14=math.nan),
            xau_long(entry_price=math.nan),
            xau_long(entry_price=math.inf),
            xau_long(entry_price=0.0),
            xau_long(entry_price=2350.505),  # off the 0.01 tick grid
            xau_long(live_spread=math.inf),
            xau_long(live_spread=-0.1),
            xau_long(pip_value_per_lot=0.0),
            xau_long(pip_value_per_lot=-10.0),
            xau_long(pip_size=0.0),
            xau_long(meta_prob=math.nan),
            xau_long(meta_prob=1.5),
            xau_long(meta_prob=-0.1),
            xau_long(direction=0),
            xau_long(direction=2),
            xau_long(usd_beta=2),
            xau_long(usd_beta=1),  # wrong sign for XAUUSD
            xau_long(price_decimals=-1),
            xau_long(symbol=""),
            xau_long(atr_14=2000.0),  # SL would be <= 0
        ],
    )
    def test_bad_signal_rejected(self, fw: RiskFirewall, signal: TradeSignal) -> None:
        assert_rejected(fw.evaluate(signal, flat_book(), now_utc=NOW), RejectCode.INVALID_INPUT)

    @pytest.mark.parametrize(
        "field_overrides",
        [
            {"is_news_blackout": None},
            {"direction": True},
            {"entry_price": "2350.50"},
        ],
    )
    def test_wrong_types_rejected(self, fw: RiskFirewall, field_overrides: dict[str, Any]) -> None:
        sig = xau_long(**field_overrides)
        assert_rejected(fw.evaluate(sig, flat_book(), now_utc=NOW), RejectCode.INVALID_INPUT)

    @pytest.mark.parametrize(
        "state",
        [
            flat_book(-5_000.0),
            flat_book(0.0),
            flat_book(math.nan),
            flat_book(100_000.0, peak_equity=math.inf),
            flat_book(100_000.0, daily_start_equity=0.0),
            flat_book(consecutive_losses=-1),
            flat_book(open_positions=(OpenPosition("XAUUSD", 1, -1, math.nan),)),
            flat_book(
                open_positions=(
                    OpenPosition("EURUSD", 1, -1, 500.0),
                    OpenPosition("EURUSD", -1, -1, 500.0),
                )
            ),
        ],
    )
    def test_bad_portfolio_rejected(self, fw: RiskFirewall, state: PortfolioState) -> None:
        assert_rejected(fw.evaluate(xau_long(), state, now_utc=NOW), RejectCode.INVALID_INPUT)

    def test_equity_too_small_for_min_lot(self, fw: RiskFirewall) -> None:
        # $500 * 1% = $5 budget; 5 / 1,500 = 0.0033 lots < 0.01
        d = fw.evaluate(xau_long(), flat_book(500.0), now_utc=NOW)
        assert_rejected(d, RejectCode.BELOW_MIN_LOT)

    def test_position_too_small_to_split_partial_when_breakeven_disabled(self) -> None:
        # $2,000 -> $20 budget -> 0.0133 -> 0.01 lots; 50% = 0.005 < 0.01 -> cannot book partial
        fw = RiskFirewall(RiskConfig(allow_breakeven_only_at_min_lot=False))
        d = fw.evaluate(xau_long(), flat_book(2_000.0), now_utc=NOW)
        assert_rejected(d, RejectCode.PARTIAL_SPLIT_IMPOSSIBLE)

    def test_naive_datetime_rejected(self, fw: RiskFirewall) -> None:
        d = fw.evaluate(xau_long(), flat_book(), now_utc=datetime(2026, 11, 30, 13, 0))
        assert_rejected(d, RejectCode.INVALID_INPUT)

    def test_non_utc_aware_datetime_normalised(self, fw: RiskFirewall) -> None:
        ist = timezone(timedelta(hours=5, minutes=30))
        t = approved_ticket(fw.evaluate(xau_long(), flat_book(), now_utc=NOW.astimezone(ist)))
        assert t["vertical_exit_utc"] == NOW + timedelta(minutes=240)
        assert t["vertical_exit_utc"].tzinfo == UTC

    def test_garbage_objects_never_raise(self, fw: RiskFirewall) -> None:
        d = fw.evaluate(None, flat_book(), now_utc=NOW)  # type: ignore[arg-type]
        assert_rejected(d, RejectCode.INVALID_INPUT)
        d = fw.evaluate(xau_long(), None, now_utc=NOW)  # type: ignore[arg-type]
        assert_rejected(d, RejectCode.INVALID_INPUT)


# --------------------------------------------------------------------------------------------
# Config can only be tightened, never loosened
# --------------------------------------------------------------------------------------------
class TestConfigInvariants:
    @pytest.mark.parametrize(
        "overrides",
        [
            {"base_risk_pct": 1.01},
            {"base_risk_pct": 0.0},
            {"base_risk_pct": math.nan},
            {"max_net_usd_exposure_pct": 2.0},
            {"daily_loss_limit_pct": 2.5},
            {"max_consecutive_losses": 4},
            {"max_spread_to_sl_ratio": 0.2},
            {"meta_prob_floor": 0.55},
            {"meta_prob_full_size": 0.60},
            {"drawdown_tiers": ((3.0, 0.75), (5.0, 0.25), (8.0, 0.0))},
            {"drawdown_tiers": ((3.0, 0.5), (5.0, 0.25), (10.0, 0.0))},
            {"drawdown_tiers": ((3.0, 0.5), (5.0, 0.25), (8.0, 0.1))},
            {"tp_r_multiple": 1.0},
            {"vertical_exit_minutes": 0},
            {"lot_step": 0.0},
            {"min_lot": 0.015},
        ],
    )
    def test_looser_or_invalid_config_raises(self, overrides: dict[str, Any]) -> None:
        with pytest.raises(ValueError):
            RiskConfig(**overrides)

    def test_tighter_config_accepted_and_applied(self) -> None:
        cfg = RiskConfig(
            base_risk_pct=0.5,
            max_net_usd_exposure_pct=1.0,
            daily_loss_limit_pct=1.5,
            max_consecutive_losses=2,
            drawdown_tiers=((2.0, 0.5), (4.0, 0.2), (6.0, 0.0)),
            max_spread_to_sl_ratio=0.10,
            meta_prob_floor=0.65,
            vertical_exit_minutes=120,
        )
        fw = RiskFirewall(cfg)
        # 100,000 * 0.5% = 500 -> 500 / 1,500 = 0.333 -> 0.33
        t = approved_ticket(fw.evaluate(xau_long(), flat_book(), now_utc=NOW))
        assert t["lots"] == 0.33
        assert t["vertical_exit_utc"] == NOW + timedelta(minutes=120)
        d = fw.evaluate(xau_long(), flat_book(consecutive_losses=2), now_utc=NOW)
        assert_rejected(d, RejectCode.CONSECUTIVE_LOSS_PAUSE)

    def test_config_is_frozen(self) -> None:
        cfg = RiskConfig()
        with pytest.raises(AttributeError):
            cfg.base_risk_pct = 5.0  # type: ignore[misc]


# --------------------------------------------------------------------------------------------
# Quant-audit upgrades: min-lot breakeven, gross risk cap, commission, account modes
# --------------------------------------------------------------------------------------------
class TestSmallAccountMinLot:
    def test_small_standard_account_breakeven_only_at_min_lot(self) -> None:
        # $250 * 1% * 1.0x = $2.50 budget; EURUSD risk/lot $150 -> 0.0167 -> 0.01 lots.
        # 50% of 0.01 = 0.005 < min lot -> BREAKEVEN_ONLY (move SL to BE at +1R).
        fw = RiskFirewall(RiskConfig.for_account_mode(AccountMode.STANDARD))
        t = approved_ticket(fw.evaluate(eur_short(meta_prob=0.80), flat_book(250.0), now_utc=NOW))
        assert t["lots"] == 0.01
        assert t["partial_close_lots"] == 0.0
        assert t["partial_mode"] == "BREAKEVEN_ONLY"
        assert t["partial_50_price"] == 1.08350  # +1R trigger level is still published
        assert t["risk_amount"] == pytest.approx(1.5)
        assert t["risk_pct"] == pytest.approx(0.6)

    def test_small_standard_account_rejected_when_breakeven_disabled(self) -> None:
        cfg = RiskConfig.for_account_mode(
            AccountMode.STANDARD, allow_breakeven_only_at_min_lot=False
        )
        d = RiskFirewall(cfg).evaluate(eur_short(meta_prob=0.80), flat_book(250.0), now_utc=NOW)
        assert_rejected(d, RejectCode.PARTIAL_SPLIT_IMPOSSIBLE)

    def test_split_50_mode_when_partial_is_tradeable(self, fw: RiskFirewall) -> None:
        t = approved_ticket(fw.evaluate(xau_long(), flat_book(), now_utc=NOW))
        assert t["partial_mode"] == "SPLIT_50"
        assert t["partial_close_lots"] == 0.33


class TestAccountModes:
    def test_presets(self) -> None:
        std = RiskConfig.for_account_mode(AccountMode.STANDARD)
        cent = RiskConfig.for_account_mode(AccountMode.CENT)
        units = RiskConfig.for_account_mode(AccountMode.UNITS)
        assert (std.lot_step, std.min_lot, std.max_lot) == (0.01, 0.01, 10.0)
        assert (cent.lot_step, cent.min_lot, cent.max_lot) == (0.01, 0.01, 50.0)
        assert (units.lot_step, units.min_lot, units.max_lot) == (1.0, 1.0, 1_000_000.0)
        assert RiskConfig.for_account_mode(AccountMode.CENT, base_risk_pct=0.5).base_risk_pct == 0.5
        with pytest.raises(ValueError):
            RiskConfig.for_account_mode(AccountMode.STANDARD, base_risk_pct=2.0)

    def test_small_cent_account_xauusd(self) -> None:
        # $100 = 10,000 USC; budget 100 USC; risk/lot = 15.00 / 0.1 * 10 USC = 1,500 USC
        # 100 / 1,500 = 0.0667 -> 0.06 cent-lots -> 90 USC risk = 0.90%; 50% = 0.03 -> SPLIT_50
        fw = RiskFirewall(RiskConfig.for_account_mode(AccountMode.CENT))
        t = approved_ticket(fw.evaluate(xau_long(), flat_book(10_000.0), now_utc=NOW))
        assert t["lots"] == 0.06
        assert t["risk_amount"] == pytest.approx(90.0)
        assert t["risk_pct"] == pytest.approx(0.90)
        assert t["partial_mode"] == "SPLIT_50"
        assert t["partial_close_lots"] == 0.03
        assert t["broker_hard_sl"] == 2335.50

    def test_units_account_small_eurusd(self) -> None:
        # $1,000 equity, size in units: pip value per unit = $0.0001.
        # budget $10; risk/unit = 15 pips * 0.0001 = $0.0015 -> 6,666.67 -> 6,666 units
        fw = RiskFirewall(RiskConfig.for_account_mode(AccountMode.UNITS))
        sig = eur_short(meta_prob=0.80, pip_value_per_lot=0.0001)
        t = approved_ticket(fw.evaluate(sig, flat_book(1_000.0), now_utc=NOW))
        assert t["lots"] == 6666.0
        assert t["partial_close_lots"] == 3333.0
        assert t["partial_mode"] == "SPLIT_50"
        assert t["risk_amount"] == pytest.approx(9.999)
        assert t["risk_amount"] <= t["risk_budget"]

    def test_standard_max_lot_10(self) -> None:
        fw = RiskFirewall(RiskConfig.for_account_mode(AccountMode.STANDARD))
        t = approved_ticket(fw.evaluate(xau_long(), flat_book(100_000_000.0), now_utc=NOW))
        assert t["lots"] == 10.0


class TestGrossOpenRisk:
    # Gross 1.0 + 0.8 + 0.6 = 2.4%; net USD = -1.0 + 0.8 + 0.6 = +0.4%
    HEDGED_BOOK = (
        OpenPosition("EURUSD", 1, -1, 1000.0),
        OpenPosition("USDJPY", 1, 1, 800.0),
        OpenPosition("USDCHF", 1, 1, 600.0),
    )

    def test_fourth_hedged_trade_blocked_by_gross_cap(self, fw: RiskFirewall) -> None:
        # XAU long at conf 0.8x: 800 / 1,500 = 0.53 lots -> $795 = 0.795% (net USD -> -0.395%,
        # well inside 1.5%), but gross 2.4% + 0.795% = 3.195% > 3.0% -> BLOCK
        d = fw.evaluate(
            xau_long(meta_prob=0.71), flat_book(open_positions=self.HEDGED_BOOK), now_utc=NOW
        )
        assert_rejected(d, RejectCode.GROSS_RISK_CAP)
        assert "2.4000% -> 3.1950%" in d.reason

    def test_blocked_even_when_net_usd_is_zero(self, fw: RiskFirewall) -> None:
        book = (
            OpenPosition("EURUSD", 1, -1, 1000.0),
            OpenPosition("USDJPY", 1, 1, 1000.0),
            OpenPosition("GBPUSD", 1, -1, 500.0),
            OpenPosition("USDCHF", 1, 1, 500.0),
        )  # gross 3.0%, net 0.0%
        assert fw.net_usd_exposure_pct(book, 100_000.0) == Decimal("0")
        d = fw.evaluate(xau_long(meta_prob=0.62), flat_book(open_positions=book), now_utc=NOW)
        assert_rejected(d, RejectCode.GROSS_RISK_CAP)

    def test_gross_fields_on_ticket(self, fw: RiskFirewall) -> None:
        book = (OpenPosition("USDJPY", 1, 1, 1000.0),)
        t = approved_ticket(fw.evaluate(xau_long(), flat_book(open_positions=book), now_utc=NOW))
        assert t["gross_open_risk_before_pct"] == pytest.approx(1.0)
        assert t["gross_open_risk_after_pct"] == pytest.approx(1.99)

    def test_gross_config_cannot_be_loosened(self) -> None:
        with pytest.raises(ValueError):
            RiskConfig(max_gross_open_risk_pct=3.5)
        with pytest.raises(ValueError):
            RiskConfig(max_gross_open_risk_pct=0.5)  # below base risk: nothing could trade
        assert RiskConfig(max_gross_open_risk_pct=2.0).max_gross_open_risk_pct == 2.0


class TestCommission:
    def test_ecn_commission_reduces_lots(self, fw: RiskFirewall) -> None:
        # Budget $800 (conf 0.8x). Without commission: 800 / 150 = 5.33 lots.
        # With $7/lot round-turn: 800 / 157 = 5.0955 -> 5.09 lots.
        no_comm = approved_ticket(fw.evaluate(eur_short(), flat_book(), now_utc=NOW))
        t = approved_ticket(
            fw.evaluate(eur_short(commission_per_lot=7.0), flat_book(), now_utc=NOW)
        )
        assert no_comm["lots"] == 5.33
        assert no_comm["commission_amount"] == 0.0
        assert t["lots"] == 5.09
        assert t["sl_loss_amount"] == pytest.approx(763.5)  # 5.09 * 150
        assert t["commission_amount"] == pytest.approx(35.63)  # 5.09 * 7
        assert t["risk_amount"] == pytest.approx(799.13)
        assert t["sl_loss_amount"] + t["commission_amount"] <= t["risk_budget"]
        assert t["risk_pct"] <= 1.0

    def test_commission_counts_toward_full_base_risk(self, fw: RiskFirewall) -> None:
        # Full 1% budget $1,000; XAU risk/lot 1,500 + 7 = 1,507 -> 0.6636 -> 0.66 lots
        t = approved_ticket(fw.evaluate(xau_long(commission_per_lot=7.0), flat_book(), now_utc=NOW))
        assert t["lots"] == 0.66
        assert t["risk_amount"] == pytest.approx(994.62)
        assert t["risk_pct"] <= 1.0

    @pytest.mark.parametrize("bad", [-1.0, math.nan, math.inf])
    def test_invalid_commission_rejected(self, fw: RiskFirewall, bad: float) -> None:
        d = fw.evaluate(eur_short(commission_per_lot=bad), flat_book(), now_utc=NOW)
        assert_rejected(d, RejectCode.INVALID_INPUT)


# --------------------------------------------------------------------------------------------
# Adversarial-audit regressions (#1 - #9)
# --------------------------------------------------------------------------------------------
class TestAudit1LiveEquityExposure:
    def test_from_ticket_stores_cash_risk(self, fw: RiskFirewall) -> None:
        t = approved_ticket(fw.evaluate(xau_long(), flat_book(), now_utc=NOW))
        pos = OpenPosition.from_ticket(t)
        assert pos.risk_amount == 990.0
        assert pos == OpenPosition("XAUUSD", 1, -1, 990.0)

    def test_net_usd_uses_current_equity_not_entry_pct(self) -> None:
        # XAU long risking $1,250 (was 1.00% when equity was 125k). Base risk 0.5%.
        # EUR long: 0.5% budget -> 3.33 lots * $150 -> 0.4995% short USD.
        fw = RiskFirewall(RiskConfig(base_risk_pct=0.5))
        book = (OpenPosition("XAUUSD", 1, -1, 1250.0),)
        # At equity 125k: live -1.0% -> net -1.4992% -> inside 1.5% -> approved.
        approved_ticket(
            fw.evaluate(eur_long(), flat_book(125_000.0, open_positions=book), now_utc=NOW)
        )
        # At equity 100k the SAME cash risk is -1.25%: stale % would give -1.4995% (pass),
        # live math gives -1.7495% -> BLOCK.
        d = fw.evaluate(eur_long(), flat_book(100_000.0, open_positions=book), now_utc=NOW)
        assert_rejected(d, RejectCode.USD_EXPOSURE_CAP)
        assert "-1.2500% -> -1.7495%" in d.reason

    def test_gross_risk_uses_current_equity(self, fw: RiskFirewall) -> None:
        # $2,600 cash risk entered at 130k equity (2.0% then) is 2.6% of 100k now.
        # New XAU long 0.795% -> live 3.395% > 3.0% (stale 2.795% would have passed).
        book = (OpenPosition("EURUSD", 1, -1, 1300.0), OpenPosition("USDJPY", 1, 1, 1300.0))
        d = fw.evaluate(xau_long(meta_prob=0.71), flat_book(open_positions=book), now_utc=NOW)
        assert_rejected(d, RejectCode.GROSS_RISK_CAP)
        assert "2.6000% -> 3.3950%" in d.reason


class TestAudit2SymbolRegistry:
    def test_broker_alias_signal_rejected(self, fw: RiskFirewall) -> None:
        d = fw.evaluate(eur_short(symbol="EURUSDM"), flat_book(), now_utc=NOW)
        assert_rejected(d, RejectCode.INVALID_INPUT)
        assert "not in the symbol registry" in d.reason

    def test_broker_alias_open_position_rejected(self, fw: RiskFirewall) -> None:
        # A fake +1 beta position must not be able to "net" against a real short-USD trade.
        book = (OpenPosition("EURUSDM", 1, 1, 1000.0),)
        d = fw.evaluate(xau_long(), flat_book(open_positions=book), now_utc=NOW)
        assert_rejected(d, RejectCode.INVALID_INPUT)

    def test_unregistered_symbol_with_fake_beta_rejected(self, fw: RiskFirewall) -> None:
        d = fw.evaluate(xau_long(symbol="XAGUSD", usd_beta=1), flat_book(), now_utc=NOW)
        assert_rejected(d, RejectCode.INVALID_INPUT)

    def test_explicitly_registered_alias_allowed(self) -> None:
        registry = (*RiskConfig().symbol_registry, ("EURUSDM", -1))
        fw = RiskFirewall(RiskConfig(symbol_registry=registry))
        t = approved_ticket(fw.evaluate(eur_short(symbol="EURUSDM"), flat_book(), now_utc=NOW))
        assert t["symbol"] == "EURUSDM"
        d = fw.evaluate(eur_short(symbol="EURUSDM", usd_beta=1), flat_book(), now_utc=NOW)
        assert_rejected(d, RejectCode.INVALID_INPUT)

    @pytest.mark.parametrize(
        "registry",
        [
            (),
            (("EURUSD", -1), ("EURUSD", -1)),
            (("EURUSD", 2),),
            (("EURUSD", True),),
            (("eurusd", -1),),
        ],
    )
    def test_invalid_registry_raises(self, registry: tuple[tuple[str, int], ...]) -> None:
        with pytest.raises(ValueError):
            RiskConfig(symbol_registry=registry)


class TestAudit3ExecutableQuote:
    QUOTE: dict[str, Any] = {  # noqa: RUF012
        "symbol": "EURUSD",
        "bid": 1.08490,
        "ask": 1.08502,
        "atr_14": 0.00100,
        "pip_value_per_lot": 10.0,
        "meta_prob": 0.80,
        "usd_beta": -1,
        "is_news_blackout": False,
        "price_decimals": 5,
        "pip_size": 0.0001,
    }

    def test_buy_uses_ask_and_exact_spread(self, fw: RiskFirewall) -> None:
        sig = TradeSignal.from_bid_ask(direction=1, **self.QUOTE)
        assert sig.entry_price == 1.08502
        assert sig.live_spread == 0.00012  # exact; float 1.08502 - 1.0849 != 0.00012
        assert 1.08502 - 1.08490 != 0.00012
        t = approved_ticket(fw.evaluate(sig, flat_book(), now_utc=NOW))
        assert t["entry_price"] == 1.08502
        assert t["broker_hard_sl"] == 1.08352

    def test_sell_uses_bid(self) -> None:
        sig = TradeSignal.from_bid_ask(direction=-1, **self.QUOTE)
        assert sig.entry_price == 1.08490
        assert sig.direction == -1

    @pytest.mark.parametrize(
        ("bid", "ask", "direction"),
        [(1.0851, 1.0850, 1), (math.nan, 1.0850, 1), (0.0, 1.0850, 1), (1.0849, 1.0850, 0)],
    )
    def test_bad_quote_raises(self, bid: float, ask: float, direction: int) -> None:
        quote = {**self.QUOTE, "bid": bid, "ask": ask}
        with pytest.raises(ValueError):
            TradeSignal.from_bid_ask(direction=direction, **quote)


class TestAudit4UsdBaseStopConversion:
    def test_usdjpy_long_valued_at_stop_price(self, fw: RiskFirewall) -> None:
        # $24k equity, 1% = $240. USDJPY 125.000, pip value $8 (=1000 JPY / 125), SL 124.700.
        # Naive: 30 pips * $8 = $240/lot -> 1.00 lot, but the real stop-out loss is
        # 100,000 * 0.300 / 124.7 = $240.58 > budget. Conservative: $8 * 125/124.7 per pip.
        sig = usdjpy(entry_price=125.0, pip_value_per_lot=8.0)
        t = approved_ticket(fw.evaluate(sig, flat_book(24_000.0), now_utc=NOW))
        assert t["sl_pip_value"] == pytest.approx(8.0 * 125.0 / 124.7)
        assert t["lots"] == 0.99
        real_stop_loss_usd = t["lots"] * 100_000 * 0.300 / 124.7
        assert real_stop_loss_usd <= t["risk_budget"] == 240.0
        assert t["risk_amount"] == pytest.approx(real_stop_loss_usd)
        assert t["risk_pct"] <= 1.0

    def test_usdjpy_short_keeps_entry_pip_value(self, fw: RiskFirewall) -> None:
        # Short: SL above entry -> USD pip value at stop is smaller; entry value is the max.
        sig = usdjpy(direction=-1, entry_price=125.0, pip_value_per_lot=8.0)
        t = approved_ticket(fw.evaluate(sig, flat_book(24_000.0), now_utc=NOW))
        assert t["sl_pip_value"] == 8.0
        assert t["lots"] == 1.0
        assert t["lots"] * 100_000 * 0.300 / 125.3 <= 240.0

    def test_usd_quote_pairs_unchanged(self, fw: RiskFirewall) -> None:
        t = approved_ticket(fw.evaluate(eur_short(), flat_book(), now_utc=NOW))
        assert t["sl_pip_value"] == 10.0


class TestAudit5UnstoppableDrawdownHalt:
    def test_stale_peak_below_daily_start_still_halts(self, fw: RiskFirewall) -> None:
        # peak_equity is stale (90k) but the day started at 100k: 92k is an 8% drawdown.
        state = flat_book(92_000.0, peak_equity=90_000.0, daily_start_equity=100_000.0)
        d = fw.evaluate(xau_long(), state, now_utc=NOW)
        assert_rejected(d, RejectCode.DRAWDOWN_HALT)
        assert d.demote_to_paper is True

    @pytest.mark.parametrize(
        "signal",
        [xau_long(entry_price=math.nan), xau_long(symbol="EURUSDM"), None],
    )
    def test_corrupted_signal_cannot_mask_halt(self, fw: RiskFirewall, signal: Any) -> None:
        state = flat_book(92_000.0, peak_equity=90_000.0, daily_start_equity=100_000.0)
        d = fw.evaluate(signal, state, now_utc=NOW)
        assert_rejected(d, RejectCode.DRAWDOWN_HALT)
        assert d.demote_to_paper is True


class TestAudit6FiniteBarriers:
    def test_short_tp_at_or_below_zero_rejected(self, fw: RiskFirewall) -> None:
        # Gold short @30.00, SL distance 15.00: partial 15.00, TP 0.00 -> invalid barrier.
        d = fw.evaluate(xau_long(direction=-1, entry_price=30.0), flat_book(), now_utc=NOW)
        assert_rejected(d, RejectCode.INVALID_INPUT)
        assert "non-positive barrier" in d.reason

    def test_ticket_float_overflow_rejected(self, fw: RiskFirewall) -> None:
        # TP = 1e308 + 2 * 7.5e307 = 2.5e308 overflows IEEE float -> must not ship inf.
        sig = xau_long(entry_price=1e308, atr_14=5e307, pip_value_per_lot=1e-300)
        d = fw.evaluate(sig, flat_book(1e12), now_utc=NOW)
        assert_rejected(d, RejectCode.INVALID_INPUT)
        assert "not finite" in d.reason


class TestAudit7IsolatedDecimalContext:
    CASES = (
        (xau_long(), flat_book(133_333.0)),
        (eur_short(commission_per_lot=7.0), flat_book(123_456.78)),
        (eur_short(live_spread=0.00018), flat_book()),
        (usdjpy(), flat_book(open_positions=(OpenPosition("XAUUSD", 1, -1, 1000.0),))),
        (eur_long(), flat_book(open_positions=(OpenPosition("XAUUSD", 1, -1, 1000.0),))),
    )

    def test_ambient_low_precision_cannot_change_decisions(self, fw: RiskFirewall) -> None:
        baseline = [fw.evaluate(s, p, now_utc=NOW) for s, p in self.CASES]
        with localcontext() as ctx:
            ctx.prec = 4
            ctx.rounding = "ROUND_UP"
            hostile = [fw.evaluate(s, p, now_utc=NOW) for s, p in self.CASES]
            assert fw.confidence_scale(0.71) == Decimal("0.8")
            assert ctx.prec == 4  # caller's context untouched
        assert hostile == baseline
        assert [d.approved for d in baseline] == [True, True, True, True, False]


class TestAudit8TickSize:
    def test_gold_005_tick_grid(self, fw: RiskFirewall) -> None:
        # Entry 2350.55, raw SL 2335.5455 -> floor to 0.05 grid = 2335.50 (dist 15.05)
        sig = xau_long(entry_price=2350.55, atr_14=10.003, tick_size=0.05)
        t = approved_ticket(fw.evaluate(sig, flat_book(), now_utc=NOW))
        assert t["tick_size"] == 0.05
        assert t["broker_hard_sl"] == 2335.50
        assert t["partial_50_price"] == 2365.60
        assert t["broker_hard_tp"] == 2380.65
        assert t["lots"] == 0.66  # 1,000 / 1,505

    def test_entry_off_custom_tick_rejected(self, fw: RiskFirewall) -> None:
        sig = xau_long(entry_price=2350.53, tick_size=0.05)
        assert_rejected(fw.evaluate(sig, flat_book(), now_utc=NOW), RejectCode.INVALID_INPUT)

    @pytest.mark.parametrize("bad", [0.0, -0.05, math.nan, math.inf])
    def test_invalid_tick_size_rejected(self, fw: RiskFirewall, bad: float) -> None:
        sig = xau_long(tick_size=bad)
        assert_rejected(fw.evaluate(sig, flat_book(), now_utc=NOW), RejectCode.INVALID_INPUT)

    def test_default_tick_from_price_decimals(self, fw: RiskFirewall) -> None:
        t = approved_ticket(fw.evaluate(xau_long(), flat_book(), now_utc=NOW))
        assert t["tick_size"] == 0.01


class TestAudit9DecimalConfidence:
    def test_decimal_meta_prob_not_rounded_through_float(self, fw: RiskFirewall) -> None:
        just_below = Decimal("0.61999999999999999999")  # float() would round to 0.62
        assert float(just_below) == 0.62
        assert fw.confidence_scale(just_below) == Decimal("0")
        just_above = Decimal("0.62000000000000000001")
        assert fw.confidence_scale(just_above) > Decimal("0.6")
        assert fw.confidence_scale(Decimal("0.71")) == Decimal("0.8")
