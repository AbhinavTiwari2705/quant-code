"""Risk engine tests — sizing math, cost model, limits."""
import pytest

from app.domain.models import Instrument, RiskParameters, Side, Signal
from app.services.kelly import KellyEstimate
from app.services.risk_engine import KELLY_MAX_MULTIPLE, RiskEngine


def make_signal(entry=1000.0, stop=990.0, t1=1015.0, t2=1025.0, side=Side.BUY):
    return Signal(
        instrument=Instrument("TEST"), side=side, entry=entry, stop_loss=stop,
        target1=t1, target2=t2, target3=None, strategy="test",
        confidence=80, probability=0.6,
    )


def test_quantity_from_fixed_fractional():
    engine = RiskEngine(RiskParameters(capital=100_000, risk_per_trade_pct=1.0,
                                       max_position_pct=100))
    plan = engine.size_position(make_signal())   # risk 1000, 10/share -> 100 shares
    assert plan.quantity == 100
    assert plan.capital_allocated == pytest.approx(100_000)


def test_max_position_caps_quantity():
    engine = RiskEngine(RiskParameters(capital=100_000, risk_per_trade_pct=1.0,
                                       max_position_pct=10))
    plan = engine.size_position(make_signal())
    assert plan.quantity == 10                    # 10k cap / 1000 entry


def test_estimated_loss_includes_costs():
    engine = RiskEngine(RiskParameters(capital=100_000, max_position_pct=100))
    plan = engine.size_position(make_signal())
    assert plan.estimated_loss > plan.risk_amount


def test_short_side_profit_sign():
    engine = RiskEngine(RiskParameters(capital=100_000, max_position_pct=100))
    plan = engine.size_position(make_signal(entry=1000, stop=1010, t1=985, t2=975,
                                            side=Side.SELL))
    assert plan.estimated_profit_t1 > 0


def test_daily_limits_block_trades():
    engine = RiskEngine(RiskParameters(capital=100_000, max_trades_per_day=1,
                                       max_position_pct=100))
    plan = engine.size_position(make_signal())
    ok, _ = engine.can_take_trade(plan)
    assert ok
    engine.register_entry(plan)
    ok, reason = engine.can_take_trade(plan)
    assert not ok and "max trades" in reason


def test_daily_loss_limit():
    engine = RiskEngine(RiskParameters(capital=100_000, max_daily_loss_pct=2.0,
                                       max_position_pct=100))
    engine.state.realized_pnl = -2500
    ok, reason = engine.can_take_trade(engine.size_position(make_signal()))
    assert not ok and "loss limit" in reason


def test_invalid_params_rejected():
    with pytest.raises(ValueError):
        RiskEngine(RiskParameters(capital=-1))
    with pytest.raises(ValueError):
        RiskEngine(RiskParameters(risk_per_trade_pct=10))


def test_zero_risk_signal_rejected():
    engine = RiskEngine(RiskParameters())
    with pytest.raises(ValueError):
        engine.size_position(make_signal(entry=1000, stop=1000))


def test_kelly_mode_falls_back_without_estimate():
    """sizing_mode='kelly' with no estimate supplied must behave identically
    to the fixed-fractional baseline — the safety fallback the plan requires."""
    baseline = RiskEngine(RiskParameters(capital=100_000, risk_per_trade_pct=1.0,
                                         max_position_pct=100))
    baseline_plan = baseline.size_position(make_signal())

    kelly_engine = RiskEngine(RiskParameters(capital=100_000, risk_per_trade_pct=1.0,
                                             max_position_pct=100, sizing_mode="kelly"))
    kelly_plan = kelly_engine.size_position(make_signal())  # no kelly_estimate passed
    assert kelly_plan.quantity == baseline_plan.quantity == 100


def test_kelly_mode_falls_back_when_estimate_unreliable():
    engine = RiskEngine(RiskParameters(capital=100_000, risk_per_trade_pct=1.0,
                                       max_position_pct=100, sizing_mode="kelly"))
    unreliable = KellyEstimate(f_full=0.5, f_half=0.25, f_quarter=0.125, mean_return_pct=1.0,
                               std_return_pct=1.0, sample_size=5, reliable=False,
                               reason="insufficient sample")
    plan = engine.size_position(make_signal(), kelly_estimate=unreliable)
    assert plan.quantity == 100  # identical to fixed-fractional


def test_kelly_mode_sizes_differently_with_reliable_estimate():
    # entry=100 (vs the make_signal default of 1000) keeps qty_by_capital
    # (100_000 * 100% // 100 = 1000) well above every qty_by_risk value
    # exercised below, isolating the risk-based sizing path being tested.
    engine = RiskEngine(RiskParameters(capital=100_000, risk_per_trade_pct=1.0,
                                       max_position_pct=100, sizing_mode="kelly"))
    reliable = KellyEstimate(f_full=0.08, f_half=0.04, f_quarter=0.02, mean_return_pct=1.0,
                             std_return_pct=5.0, sample_size=40, reliable=True, reason="ok")
    signal = make_signal(entry=100.0, stop=90.0, t1=115.0, t2=125.0)
    plan = engine.size_position(signal, kelly_estimate=reliable)
    # f_quarter=0.02 -> risk_amount = 100_000 * 0.02 = 2000; risk_per_share=10 -> qty=200
    assert plan.quantity == 200
    assert plan.quantity != 100  # differs from the fixed-fractional baseline


def test_kelly_capped_by_multiple():
    engine = RiskEngine(RiskParameters(capital=100_000, risk_per_trade_pct=1.0,
                                       max_position_pct=100, sizing_mode="kelly"))
    huge = KellyEstimate(f_full=1.0, f_half=0.5, f_quarter=0.25, mean_return_pct=10.0,
                         std_return_pct=5.0, sample_size=40, reliable=True, reason="ok")
    signal = make_signal(entry=100.0, stop=90.0, t1=115.0, t2=125.0)
    plan = engine.size_position(signal, kelly_estimate=huge)
    # capped at risk_per_trade_pct * KELLY_MAX_MULTIPLE = 3% -> risk_amount = 3000 -> qty=300
    max_qty = int((100_000 * 1.0 * KELLY_MAX_MULTIPLE / 100) // 10)
    assert plan.quantity == max_qty
    assert plan.quantity < int(100_000 * 0.5 // 10)  # far less than the uncapped f_half would imply


# ------------------------------------------------ loss-streak throttle

def test_loss_streak_shrinks_size():
    engine = RiskEngine(RiskParameters(capital=100_000, risk_per_trade_pct=1.0,
                                       max_position_pct=100, max_daily_loss_pct=100.0))
    baseline_qty = engine.size_position(make_signal()).quantity  # 100
    engine.state.consecutive_losses = 1
    plan_after_one_loss = engine.size_position(make_signal())
    # shrink_factor=0.5 -> risk halved -> qty halved
    assert plan_after_one_loss.quantity == baseline_qty // 2

    engine.state.consecutive_losses = 2
    plan_after_two_losses = engine.size_position(make_signal())
    assert plan_after_two_losses.quantity < plan_after_one_loss.quantity


def test_loss_streak_floored_at_min_multiplier():
    engine = RiskEngine(RiskParameters(capital=100_000, risk_per_trade_pct=1.0,
                                       max_position_pct=100, max_daily_loss_pct=100.0,
                                       loss_streak_min_multiplier=0.25))
    baseline_qty = engine.size_position(make_signal()).quantity  # 100
    engine.state.consecutive_losses = 10  # 0.5**10 would be far below the floor
    plan = engine.size_position(make_signal())
    assert plan.quantity == pytest.approx(baseline_qty * 0.25, abs=1)


def test_win_resets_loss_streak():
    engine = RiskEngine(RiskParameters(capital=100_000, risk_per_trade_pct=1.0,
                                       max_position_pct=100))
    plan = engine.size_position(make_signal())
    engine.register_entry(plan)
    engine.register_exit(plan, pnl=-500)
    engine.register_exit(plan, pnl=-500)
    assert engine.state.consecutive_losses == 2
    engine.register_exit(plan, pnl=500)
    assert engine.state.consecutive_losses == 0


def test_loss_streak_throttle_can_be_disabled():
    engine = RiskEngine(RiskParameters(capital=100_000, risk_per_trade_pct=1.0,
                                       max_position_pct=100, max_daily_loss_pct=100.0,
                                       loss_streak_throttle_enabled=False))
    baseline_qty = engine.size_position(make_signal()).quantity
    engine.state.consecutive_losses = 3
    plan = engine.size_position(make_signal())
    assert plan.quantity == baseline_qty


# -------------------------------------------------- drawdown scaling

def test_drawdown_scaling_shrinks_size_as_pnl_worsens():
    engine = RiskEngine(RiskParameters(capital=100_000, risk_per_trade_pct=1.0,
                                       max_position_pct=100, max_daily_loss_pct=4.0,
                                       drawdown_scaling_min_multiplier=0.2))
    baseline_qty = engine.size_position(make_signal()).quantity  # 100

    engine.state.realized_pnl = -2000  # halfway to the 4000 daily loss limit
    half_dd_qty = engine.size_position(make_signal()).quantity
    assert half_dd_qty < baseline_qty

    engine.state.realized_pnl = -3900  # nearly at the limit
    near_limit_qty = engine.size_position(make_signal()).quantity
    assert near_limit_qty < half_dd_qty
    # multiplier floors at 0.2 as drawdown_frac -> 1.0
    assert near_limit_qty == pytest.approx(baseline_qty * 0.2, abs=1)


def test_drawdown_scaling_noop_when_pnl_positive():
    engine = RiskEngine(RiskParameters(capital=100_000, risk_per_trade_pct=1.0,
                                       max_position_pct=100))
    baseline_qty = engine.size_position(make_signal()).quantity
    engine.state.realized_pnl = 1000
    plan = engine.size_position(make_signal())
    assert plan.quantity == baseline_qty


def test_drawdown_scaling_can_be_disabled():
    engine = RiskEngine(RiskParameters(capital=100_000, risk_per_trade_pct=1.0,
                                       max_position_pct=100, max_daily_loss_pct=4.0,
                                       drawdown_scaling_enabled=False))
    baseline_qty = engine.size_position(make_signal()).quantity
    engine.state.realized_pnl = -3900
    plan = engine.size_position(make_signal())
    assert plan.quantity == baseline_qty


def test_loss_streak_and_drawdown_compound():
    engine = RiskEngine(RiskParameters(capital=100_000, risk_per_trade_pct=1.0,
                                       max_position_pct=100, max_daily_loss_pct=4.0))
    baseline_qty = engine.size_position(make_signal()).quantity
    engine.state.consecutive_losses = 1     # 0.5x from streak
    engine.state.realized_pnl = -2000       # ~0.6x from drawdown (halfway, floor 0.2)
    plan = engine.size_position(make_signal())
    assert plan.quantity < baseline_qty // 2  # stacked, so stricter than either alone
