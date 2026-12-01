"""Tests fuer den Lab-Backtest (SPEC §3 "Lab-Backtest", Befehl backtest).

Erwartungswerte sind von Hand an kleinen Serien gerechnet (Kommentare zeigen die
Rechnung). Kein Netzwerk: Bars werden direkt aus DataFrames gebaut oder synthetisch
erzeugt.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from strategy_desk import cli, lab, metrics
from strategy_desk.config import Config, EngineConfig, LabConfig
from strategy_desk.data import Bars
from strategy_desk.net import DataError

FREQ = {"1h": "1h", "4h": "4h", "8h": "8h", "1d": "1D"}
NOCOST = EngineConfig(fee_bp=0.0, slippage_bp=0.0, funding_bp_8h=0.0)
COST_ONLY = EngineConfig(fee_bp=4.5, slippage_bp=2.0, funding_bp_8h=0.0)  # 6.5 bp je Seite
FUND_ONLY = EngineConfig(fee_bp=0.0, slippage_bp=0.0, funding_bp_8h=1.0)
PLAIN = LabConfig(capital=1000.0, leverage=1.0, size_frac=1.0)
LABELS = ["Gesamtreturn", "Max-Drawdown", "Win-Rate", "Sharpe", "Profit Factor",
          "Geschlossene Trades", "Gezahlte Fees"]


def make_bars(close, tf="1d", start="2024-01-01", symbol="TEST", source="csv", times=None):
    close = np.asarray(close, dtype=np.float64)
    if times is None:
        idx = pd.date_range(start, periods=len(close), freq=FREQ[tf], tz="UTC", name="t")
    else:
        idx = pd.DatetimeIndex(pd.to_datetime(list(times), utc=True), name="t")
    df = pd.DataFrame({"open": close, "high": close, "low": close, "close": close,
                       "volume": np.ones(len(close))}, index=idx)
    return Bars(df, symbol, tf, source)


def run(close, pos, lab_cfg=PLAIN, eng=NOCOST, tf="1d", start=0, end=None):
    bars = make_bars(close, tf=tf)
    return lab.lab_backtest(bars, np.asarray(pos, dtype=float), lab_cfg, eng, start, end)


def approx(x, rel=1e-12, abs=1e-9):
    return pytest.approx(x, rel=rel, abs=abs)


def _ascii(text: str) -> None:
    text.encode("ascii")


# ---------------------------------------------------------------------------
# Strategie-Platzhalter und Parameter
# ---------------------------------------------------------------------------
def test_hold_positions_and_lookup():
    bars = make_bars([1.0, 2.0, 3.0])
    pos = lab.hold_positions(bars, {})
    assert pos.dtype == np.float64 and pos.tolist() == [1.0, 1.0, 1.0]
    assert lab.get_position_fn("hold") is lab.hold_positions
    assert lab.PLACEHOLDER_STRATEGIES == {"hold": lab.hold_positions}


def test_unknown_strategy_lists_all_names():
    with pytest.raises(ValueError) as exc:
        lab.get_position_fn("nope")
    msg = str(exc.value)
    assert msg == ("Strategie 'nope' unbekannt. Verfuegbar: hold, ema_cross, donchian, "
                   "rsi_revert, zscore_revert, tsmom")
    assert "Phase 3" not in msg
    assert lab.strategy_names() == ["hold", "ema_cross", "donchian", "rsi_revert", "zscore_revert", "tsmom"]


def test_get_position_fn_templates():
    from strategy_desk import strategies

    bars = make_bars(np.linspace(100.0, 130.0, 80))
    for name in strategies.names():
        fn = lab.get_position_fn(name)
        pos = fn(bars, {})
        assert pos.tolist() == strategies.get(name).position_fn(bars, {}).tolist()
        assert pos.dtype == np.float64 and len(pos) == 80


def test_resolve_strategy_params():
    from strategy_desk import strategies

    fn, used, ignored = lab.resolve_strategy("hold", {"fast": 20})
    assert fn is lab.hold_positions and used == {} and ignored == {"fast": 20}
    fn, used, ignored = lab.resolve_strategy("ema_cross", {"mult": 3})
    assert used == {"fast": 20, "mult": 3.0} and ignored == {}
    assert list(used) == ["fast", "mult"] and type(used["mult"]) is float
    assert lab.resolve_strategy("donchian", None)[1] == strategies.get("donchian").defaults
    for bad in ({"slow": 50}, {"fast": 4}, {"fast": 51}, {"fast": 20.5}, {"mult": "x"}, {"mult": True}):
        with pytest.raises(ValueError):
            lab.resolve_strategy("ema_cross", bad)
    with pytest.raises(ValueError, match="Verfuegbar: hold, ema_cross"):
        lab.resolve_strategy("nope", {})


def test_run_backtest_template_full_params_and_validation(tmp_path):
    cfg = Config()
    cfg.paths.root = tmp_path
    cfg.lab = LabConfig(strategy="ema_cross", capital=1000.0, leverage=1.0, size_frac=1.0, months=12)
    cfg.engine = NOCOST
    close = 100.0 * np.exp(np.cumsum(np.sin(np.arange(200) / 9.0) * 0.01))
    bars = make_bars(close)
    res, b, info = lab.run_backtest("TEST", cfg, params={"fast": 5}, bars=bars)
    assert b is bars
    assert res.params == {"fast": 5, "mult": 2.5} and info["params"] == {"fast": 5, "mult": 2.5}
    assert info["ignored_params"] == {}
    text = lab.format_result(res, "TEST", cfg)
    assert "Params               fast=5 mult=2.5" in text and "Strategie            ema_cross" in text
    # ungueltige Params: ValueError vor dem Laden (bars=None wuerde sonst laden)
    with pytest.raises(ValueError, match="ausserhalb"):
        lab.run_backtest("TEST", cfg, params={"fast": 1000})


def test_parse_params_types():
    p = lab.parse_params(["fast=20", "mult=2.5", "mode=x", "neg=-3", "tiny=1e-3", "f2=20.0"])
    assert p == {"fast": 20, "mult": 2.5, "mode": "x", "neg": -3, "tiny": 0.001, "f2": 20.0}
    assert type(p["fast"]) is int and type(p["neg"]) is int
    assert type(p["mult"]) is float and type(p["f2"]) is float
    assert list(p) == ["fast", "mult", "mode", "neg", "tiny", "f2"]  # Einfuegereihenfolge
    assert lab.parse_params(None) == {} and lab.parse_params([]) == {}
    assert lab.parse_params(["a=b=c"]) == {"a": "b=c"}


@pytest.mark.parametrize("bad", [["fast"], ["=3"], ["fast="], ["a=1", "a=2"], ["x=nan"], ["x=inf"]])
def test_parse_params_errors(bad):
    with pytest.raises(ValueError):
        lab.parse_params(bad)


def test_format_params():
    assert lab.format_params({}) == "keine"
    assert lab.format_params({"fast": 20, "mult": 2.5, "m": "x"}) == "fast=20 mult=2.5 m=x"


# ---------------------------------------------------------------------------
# Buchhaltung
# ---------------------------------------------------------------------------
def test_hold_no_costs_final_equity_exact():
    close = [100.0, 110.0, 99.0, 120.0, 130.0]
    res = run(close, [1] * 5)
    assert res.final_equity == approx(1000.0 * 130.0 / 100.0)
    assert res.total_return == approx(0.3)
    assert res.fees_paid == 0.0 and res.funding_paid == 0.0
    # Teilfenster [1, 4): Endequity = capital * close[3] / close[1]
    sub = run(close, [1] * 5, start=1, end=4)
    assert sub.final_equity == approx(1000.0 * 120.0 / 110.0)
    assert sub.n_bars == 3 and len(sub.equity) == 3


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_hold_no_costs_random_series(seed):
    rng = np.random.default_rng(seed)
    close = 100.0 * np.exp(np.cumsum(rng.normal(0, 0.02, 300)))
    res = run(close, np.ones(300), tf="4h")
    assert res.final_equity == approx(1000.0 * close[-1] / close[0])
    start, end = 50, 250
    res = run(close, np.ones(300), tf="4h", start=start, end=end)
    assert res.final_equity == approx(1000.0 * close[end - 1] / close[start])


def test_entry_costs_exactly_one_side():
    # Notional = 0.95 * 1000 * 2 = 1900; Kosten = 1900 * 0.00065 = 1.235
    res = run([100.0] * 5, [1] * 5, lab_cfg=LabConfig(capital=1000.0, leverage=2.0, size_frac=0.95),
              eng=COST_ONLY)
    assert res.fees_paid == approx(1.235)
    assert res.fee_part == approx(1900 * 0.00045)        # 0.855
    assert res.slippage_part == approx(1900 * 0.0002)    # 0.38
    assert res.final_equity == approx(998.765)
    assert res.equity.tolist() == pytest.approx([998.765] * 5, rel=1e-12)
    assert res.n_closed_trades == 0 and res.trades == []
    assert res.open_position["qty"] == approx(19.0) and res.open_position["side"] == "long"
    assert res.open_position["pnl"] == approx(-1.235)
    assert res.open_position["fees"] == approx(1.235)


def test_flip_costs_two_sides():
    # t0: long auf, N=1900, Kosten 1.235 -> 998.765
    # t2: Flip: long zu (1900 -> 1.235) -> 997.53; short auf N=0.95*2*997.53=1895.307,
    #     Kosten 1.23194955 -> 996.29805045  (2 Seiten an einer Bar)
    # t4: short zu: 1895.307 * 0.00065 = 1.23194955 -> 995.0661009
    lab_cfg = LabConfig(capital=1000.0, leverage=2.0, size_frac=0.95)
    res = run([100.0] * 5, [1, 1, -1, -1, 0], lab_cfg=lab_cfg, eng=COST_ONLY)
    exp = [998.765, 998.765, 996.29805045, 996.29805045, 995.0661009]
    assert res.equity.tolist() == pytest.approx(exp, rel=1e-12)
    assert res.equity[1] - res.equity[2] == approx(1.235 + 1.23194955)
    assert res.fees_paid == approx(2 * 1.235 + 2 * 1.23194955)
    assert res.fee_part == approx(0.00045 * (1900 * 2 + 1895.307 * 2))
    assert res.slippage_part == approx(0.0002 * (1900 * 2 + 1895.307 * 2))
    assert res.fees_paid == approx(res.fee_part + res.slippage_part)
    long_tr, short_tr = res.trades
    assert (long_tr["side"], long_tr["reason"], long_tr["qty"]) == ("long", "flip", approx(19.0))
    assert long_tr["pnl"] == approx(-2.47) and long_tr["fees"] == approx(2.47)
    assert (short_tr["side"], short_tr["reason"]) == ("short", "signal")
    assert short_tr["qty"] == approx(-18.95307)
    assert short_tr["pnl"] == approx(-2 * 1.23194955)
    assert long_tr["exit_time"] == short_tr["entry_time"]
    assert res.n_closed_trades == 2 and res.win_rate == 0.0 and res.open_position is None


def test_flip_via_own_position_fn_in_run_backtest(monkeypatch, tmp_path):
    seen = {}

    def flipper(bars, params):
        seen["n"] = len(bars)
        seen["params"] = params
        return np.array([1, 1, -1, -1, 0], dtype=float)

    monkeypatch.setitem(lab.PLACEHOLDER_STRATEGIES, "flipper", flipper)
    cfg = Config()
    cfg.paths.root = tmp_path
    cfg.lab = LabConfig(strategy="flipper", capital=1000.0, leverage=2.0, size_frac=0.95, months=12)
    cfg.engine = COST_ONLY
    bars = make_bars([100.0] * 5)
    res, b, info = lab.run_backtest("TEST", cfg, params={"k": 3}, bars=bars)
    assert b is bars and seen == {"n": 5, "params": {"k": 3}}
    assert res.final_equity == approx(995.0661009)
    assert res.params == {"k": 3} and info["ignored_params"] == {}
    assert info["start_idx"] == 0 and info["end_idx"] == 5


def test_funding_sign_long_pays_short_receives():
    # 8h-Bars, 1 bp je 8h -> f = 1e-4 je Bar; Notional 1000; Funding nur zwischen Bars (2x)
    long_ = run([100.0] * 3, [1, 1, 1], eng=FUND_ONLY, tf="8h")
    short = run([100.0] * 3, [-1, -1, -1], eng=FUND_ONLY, tf="8h")
    flat = run([100.0] * 3, [0, 0, 0], eng=FUND_ONLY, tf="8h")
    assert long_.funding_paid == approx(0.2) and long_.final_equity == approx(999.8)
    assert short.funding_paid == approx(-0.2) and short.final_equity == approx(1000.2)
    assert flat.funding_paid == 0.0 and flat.final_equity == 1000.0
    # 4h = halbe 8h-Rate
    half = run([100.0] * 3, [1, 1, 1], eng=FUND_ONLY, tf="4h")
    assert half.funding_paid == approx(0.1)
    # letzte Bar ohne Funding: 2 Bars -> nur 1x
    assert run([100.0] * 2, [1, 1], eng=FUND_ONLY, tf="8h").funding_paid == approx(0.1)


def test_funding_on_current_notional():
    # qty = 10; Bar 0: 10*100*1e-4 = 0.1; Bar 1: 10*200*1e-4 = 0.2
    res = run([100.0, 200.0, 200.0], [1, 1, 1], eng=FUND_ONLY, tf="8h")
    assert res.funding_paid == approx(0.3)
    assert res.final_equity == approx(1000.0 + 10 * 100.0 - 0.3)
    assert res.open_position["funding"] == approx(0.3)


def test_leverage_two_doubles_pnl():
    one = run([100.0, 110.0], [1, 1])
    two = run([100.0, 110.0], [1, 1], lab_cfg=LabConfig(capital=1000.0, leverage=2.0, size_frac=1.0))
    assert one.final_equity == approx(1100.0) and two.final_equity == approx(1200.0)
    assert (two.final_equity - 1000.0) == approx(2 * (one.final_equity - 1000.0))
    assert two.returns[1] == approx(0.2) and one.returns[1] == approx(0.1)
    # feste Menge: auch ueber viele Bars genau doppelter PnL (ohne Kosten)
    rng = np.random.default_rng(5)
    close = 100.0 * np.exp(np.cumsum(rng.normal(0, 0.01, 50)))
    a = run(close, np.ones(50))
    b = run(close, np.ones(50), lab_cfg=LabConfig(capital=1000.0, leverage=2.0, size_frac=1.0))
    assert b.final_equity - 1000.0 == approx(2 * (a.final_equity - 1000.0))


def test_size_frac_scales_notional():
    res = run([100.0, 110.0], [1, 1], lab_cfg=LabConfig(capital=1000.0, leverage=1.0, size_frac=0.5))
    assert res.final_equity == approx(1050.0)  # qty = 500/100 = 5 -> +50


# ---------------------------------------------------------------------------
# Liquidation (vereinfacht)
# ---------------------------------------------------------------------------
def test_equity_clamps_at_zero_and_no_trading_after():
    # Hebel 2, qty = 20; 100 -> 40: PnL -1200 -> Equity -200 -> auf 0 geklemmt
    lab_cfg = LabConfig(capital=1000.0, leverage=2.0, size_frac=1.0)
    close = [100.0, 100.0, 40.0, 50.0, 60.0, 10.0]
    res = run(close, [1, 1, 1, -1, 1, -1], lab_cfg=lab_cfg)
    assert res.equity.tolist() == [1000.0, 1000.0, 0.0, 0.0, 0.0, 0.0]
    assert res.liquidated is True
    assert res.final_equity == 0.0 and res.total_return == -1.0 and res.max_drawdown == 1.0
    assert res.returns.tolist() == [0.0, 0.0, -1.0, 0.0, 0.0, 0.0]
    assert np.all(np.isfinite(res.returns))
    assert len(res.trades) == 1 and res.open_position is None
    tr = res.trades[0]
    assert tr["reason"] == "liquidation" and tr["exit_price"] == 40.0
    assert tr["pnl"] == approx(-1000.0)  # auf verlorenen Betrag begrenzt
    assert res.win_rate == 0.0


def test_liquidation_with_costs_no_fees_after():
    # N = 2000, Kosten 1.3 -> 998.7; 100 -> 40: -1200 -> -201.3 -> 0
    lab_cfg = LabConfig(capital=1000.0, leverage=2.0, size_frac=1.0)
    res = run([100.0, 40.0, 50.0, 60.0], [1, 1, -1, 1], lab_cfg=lab_cfg, eng=COST_ONLY)
    assert res.liquidated and res.final_equity == 0.0
    assert res.fees_paid == approx(1.3)
    assert res.trades[0]["pnl"] == approx(-1000.0)
    assert res.n_closed_trades == 1


def test_short_liquidation():
    lab_cfg = LabConfig(capital=1000.0, leverage=2.0, size_frac=1.0)
    res = run([100.0, 160.0, 100.0], [-1, -1, -1], lab_cfg=lab_cfg)  # qty -20: -1200
    assert res.liquidated and res.equity.tolist() == [1000.0, 0.0, 0.0]
    assert res.trades[0]["side"] == "short" and res.trades[0]["exit_price"] == 160.0


def test_liquidation_by_closing_costs_opens_nothing():
    # Hebel 100: N = 100000, Kosten 65 -> 935, qty 1000; 100 -> 99.1: -900 -> 35
    # Flip an t1: Schlusskosten 1000*99.1*0.00065 = 64.415 > 35 -> Equity 0, kein Short
    # bezahlt werden kann nur, was da ist: Schlusskosten auf 35 begrenzt
    lab_cfg = LabConfig(capital=1000.0, leverage=100.0, size_frac=1.0)
    res = run([100.0, 99.1, 99.1], [1, -1, -1], lab_cfg=lab_cfg, eng=COST_ONLY)
    assert res.liquidated and res.final_equity == 0.0
    assert res.fees_paid == approx(65.0 + 35.0)
    assert res.fee_part + res.slippage_part == approx(res.fees_paid)
    assert len(res.trades) == 1 and res.trades[0]["reason"] == "flip"
    assert res.trades[0]["pnl"] == approx(-1000.0)
    assert res.open_position is None


# ---------------------------------------------------------------------------
# Trades, Win-Rate, offene Position
# ---------------------------------------------------------------------------
def test_win_rate_per_closed_trade():
    # long 100->110 (+100), short 110->120 (-100), long ab 120 offen (+41.67)
    close = [100.0, 105.0, 110.0, 110.0, 115.0, 120.0, 120.0, 125.0]
    res = run(close, [1, 1, 0, -1, -1, 0, 1, 1])
    assert res.equity.tolist() == pytest.approx(
        [1000, 1050, 1100, 1100, 1050, 1000, 1000, 1000 + 1000 / 120 * 5], rel=1e-12)
    assert res.n_closed_trades == 2 and res.win_rate == 0.5
    assert [t["pnl"] for t in res.trades] == pytest.approx([100.0, -100.0], rel=1e-12)
    assert [t["reason"] for t in res.trades] == ["signal", "signal"]
    assert res.trades[1]["qty"] == approx(-10.0)
    op = res.open_position
    assert op["side"] == "long" and op["pnl"] == approx(1000 / 120 * 5)
    assert op["mark_price"] == 125.0
    bars = make_bars(close)
    assert res.trades[0]["entry_time"] == bars.times[0] and res.trades[0]["exit_time"] == bars.times[2]


def test_trade_pnl_includes_costs_of_both_sides():
    # Preis-PnL +0.5, Kosten 0.65 (auf) + 10*100.05*0.00065 = 0.650325 (zu) -> -0.800325
    res = run([100.0, 100.05, 100.05], [1, 0, 0], eng=COST_ONLY)
    assert res.trades[0]["pnl"] == approx(0.5 - 0.65 - 0.650325)
    assert res.win_rate == 0.0
    assert run([100.0, 100.05, 100.05], [1, 0, 0]).win_rate == 1.0  # ohne Kosten Gewinner


def test_trade_pnl_includes_funding():
    # Short 3 Bars bei konstantem Preis, erhaelt 3 x 0.1 Funding -> Gewinner
    res = run([100.0] * 4, [-1, -1, -1, 0], eng=FUND_ONLY, tf="8h")
    assert res.trades[0]["pnl"] == approx(0.3) and res.trades[0]["funding"] == approx(-0.3)
    assert res.funding_paid == approx(-0.3) and res.win_rate == 1.0


def test_open_position_not_counted_as_closed():
    res = run([100.0, 120.0, 130.0], [1, 1, 1])
    assert res.n_closed_trades == 0 and res.win_rate is None and res.trades == []
    assert res.open_position is not None and res.open_position["pnl"] == approx(300.0)
    text = lab.format_result(res, "TEST", Config())
    assert "n/a" in text


def test_accounting_invariants_random():
    rng = np.random.default_rng(11)
    n = 400
    close = 100.0 * np.exp(np.cumsum(rng.normal(0, 0.01, n)))
    pos = rng.choice([-1.0, 0.0, 1.0], size=n, p=[0.3, 0.2, 0.5])
    pos = np.repeat(pos[::8], 8)[:n]  # Bloecke -> echte Haltedauern
    eng = EngineConfig()
    res = run(close, pos, lab_cfg=LabConfig(capital=1000.0, leverage=3.0, size_frac=0.9), eng=eng,
              tf="4h", start=37)
    open_pnl = res.open_position["pnl"] if res.open_position else 0.0
    open_fees = res.open_position["fees"] if res.open_position else 0.0
    open_fund = res.open_position["funding"] if res.open_position else 0.0
    assert not res.liquidated and res.n_closed_trades > 10
    assert 1000.0 + sum(t["pnl"] for t in res.trades) + open_pnl == approx(res.final_equity, rel=1e-10)
    assert sum(t["fees"] for t in res.trades) + open_fees == approx(res.fees_paid, rel=1e-10)
    assert sum(t["funding"] for t in res.trades) + open_fund == approx(res.funding_paid, rel=1e-10)
    assert res.fees_paid == approx(res.fee_part + res.slippage_part, rel=1e-12)
    assert 1000.0 * np.prod(1.0 + res.returns) == approx(res.final_equity, rel=1e-10)


def test_hold_with_costs_and_funding_matches_formula():
    # final = capital - Einstiegskosten + qty*(c_end - c_start) - sum_t qty*c[t]*f (t < end-1)
    rng = np.random.default_rng(3)
    close = 100.0 * np.exp(np.cumsum(rng.normal(0, 0.01, 120)))
    eng = EngineConfig()
    lab_cfg = LabConfig(capital=1000.0, leverage=2.0, size_frac=0.95)
    res = run(close, np.ones(120), lab_cfg=lab_cfg, eng=eng, tf="4h")
    notional = 0.95 * 1000.0 * 2.0
    qty = notional / close[0]
    f = eng.funding_per_bar("4h")
    exp = 1000.0 - notional * eng.cost_per_side + qty * (close[-1] - close[0]) - qty * f * close[:-1].sum()
    assert res.final_equity == approx(exp, rel=1e-12)
    assert res.funding_paid == approx(qty * f * close[:-1].sum(), rel=1e-12)


# ---------------------------------------------------------------------------
# Kennzahlen
# ---------------------------------------------------------------------------
def test_metrics_from_equity_curve_hand_calc():
    # eq = [1000, 1200, 900, 1300]; mit Startkapital: returns [0, 0.2, -0.25, 4/9]
    res = run([100.0, 120.0, 90.0, 130.0], [1, 1, 1, 1])
    r = np.array([0.0, 0.2, -0.25, 400.0 / 900.0])
    assert res.returns.tolist() == pytest.approx(r.tolist(), rel=1e-12)
    assert res.max_drawdown == approx(0.25)
    assert res.total_return == approx(0.3)
    assert res.profit_factor == approx((0.2 + 400.0 / 900.0) / 0.25)
    mean = r.mean()
    std = math.sqrt(((r - mean) ** 2).sum() / 3)
    assert res.sharpe == approx(mean / std * math.sqrt(365.0), rel=1e-12)
    assert res.sharpe == metrics.sharpe(res.returns, 365.0)
    assert res.profit_factor == metrics.profit_factor(res.returns, 20.0)
    assert res.start_time == pd.Timestamp("2024-01-01", tz="UTC")
    assert res.end_time == pd.Timestamp("2024-01-04", tz="UTC")


def test_profit_factor_capped_without_losses():
    res = run([100.0, 101.0, 102.0, 103.0], [1, 1, 1, 1])
    assert res.profit_factor == 20.0
    text = lab.format_result(res, "TEST", Config())
    assert "20.00 (Deckel 20)" in text


def test_no_drawdown_is_zero():
    assert run([100.0, 101.0, 102.0], [1, 1, 1]).max_drawdown == 0.0
    flat = run([100.0, 50.0, 200.0], [0, 0, 0])
    assert flat.max_drawdown == 0.0 and flat.final_equity == 1000.0
    assert flat.sharpe == 0.0 and flat.profit_factor == 0.0 and flat.win_rate is None


# ---------------------------------------------------------------------------
# Fenster
# ---------------------------------------------------------------------------
def test_positions_before_start_ignored():
    close = [100.0, 50.0, 100.0, 110.0, 121.0]
    res = run(close, [1, 1, 1, 1, 1], eng=COST_ONLY, start=2)
    # Einstieg an Bar 2 (1 Seite): 1000 - 0.65 + 10 * (121 - 100)
    assert res.final_equity == approx(1000.0 - 0.65 + 210.0)
    assert res.fees_paid == approx(0.65)
    assert res.open_position["entry_time"] == make_bars(close).times[2]
    # identisch zum Backtest auf der abgeschnittenen Serie
    cut = lab.lab_backtest(make_bars(close[2:], start="2024-01-03"), np.ones(3), PLAIN, COST_ONLY)
    assert res.equity.tolist() == cut.equity.tolist()
    # vor start short -> trotzdem nur ein Long-Einstieg, kein geschlossener Trade
    res2 = run(close, [-1, -1, 1, 1, 1], eng=COST_ONLY, start=2)
    assert res2.n_closed_trades == 0 and res2.fees_paid == approx(0.65)
    # pos[start] == 0 -> flat am Fensteranfang, Einstieg erst an Bar 3
    res3 = run(close, [1, 1, 0, 1, 1], eng=COST_ONLY, start=2)
    assert res3.equity[0] == 1000.0
    assert res3.final_equity == approx(1000.0 - 0.65 + 1000.0 / 110.0 * 11.0)


def test_window_months_daily():
    bars = make_bars(np.linspace(100, 200, 800), tf="1d", start="2023-01-01")
    assert bars.times[-1] == pd.Timestamp("2025-03-10", tz="UTC")
    # cutoff 2024-03-10 = Tag 365 + 31 + 29 + 9 = 434 (2024 Schaltjahr)
    assert lab.window_slice(bars, 12) == (434, 800)
    assert lab.window_slice(bars, 1) == (771, 800)    # 2025-02-10 = 731 + 31 + 9
    assert lab.window_slice(bars, 24) == (68, 800)    # 2023-03-10 = 31 + 28 + 9
    info = lab.window_info(bars, 26)                  # 2023-01-10 -> Tag 9, nicht zu kurz
    assert (info["start"], info["short"], info["notice"]) == (9, False, None)
    info = lab.window_info(bars, 27)                  # 2022-12-10 liegt vor den Daten
    assert info["start"] == 0 and info["short"] is True
    assert "Daten kuerzer als das Fenster (27 Monate)" in info["notice"]


def test_window_boundary_and_gaps():
    bars = make_bars(np.ones(367) * 100.0, tf="1d", start="2024-01-01")  # bis 2025-01-01
    info = lab.window_info(bars, 12)
    assert info["start"] == 0 and info["short"] is False  # cutoff == erste Bar
    gap = make_bars([1.0, 2.0, 3.0, 4.0], times=["2024-01-01", "2024-06-01", "2024-12-15", "2025-01-01"])
    assert lab.window_slice(gap, 6) == (2, 4)   # cutoff 2024-07-01 -> erste Bar danach
    with pytest.raises(DataError):
        lab.window_slice(make_bars([1.0, 2.0, 3.0], times=["2020-01-01", "2020-01-02", "2025-01-01"]), 1)
    with pytest.raises(DataError):
        lab.window_slice(make_bars([1.0]), 12)
    for bad in (0, -1, 1.5, True, "12"):
        with pytest.raises(ValueError):
            lab.window_slice(bars, bad)


def test_window_4h_twelve_months_synthetic(tmp_path):
    cfg = Config()
    cfg.paths.root = tmp_path
    cfg.data.source = "synthetic"
    cfg.data.synthetic_edge = 0.5
    res, bars, info = lab.run_backtest("BTC", cfg)
    assert res.end_time == bars.times[-1]
    assert res.start_time == res.end_time - pd.DateOffset(months=12)
    assert res.n_bars == 2191 and res.n_total_bars == len(bars) == cfg.data.synthetic_bars
    assert info["window_short"] is False and info["start_idx"] == len(bars) - 2191
    # Positionen auf voller Serie, Backtest nur im Fenster: Einstieg an der ersten Fenster-Bar
    assert res.open_position["entry_time"] == res.start_time
    assert res.n_closed_trades == 0 and res.fees_paid == approx(1900 * 0.00065)


def test_run_backtest_short_data_notice(tmp_path):
    cfg = Config()
    cfg.paths.root = tmp_path
    bars = make_bars(np.linspace(100, 110, 30), tf="1d")
    res, _b, info = lab.run_backtest("TEST", cfg, bars=bars)
    assert info["window_short"] and res.n_bars == 30
    text = lab.format_result(res, "TEST", cfg)
    assert "Hinweis: Daten kuerzer als das Fenster (12 Monate)" in text


def test_run_backtest_hold_ignores_params(tmp_path):
    cfg = Config()
    cfg.paths.root = tmp_path
    res, _b, info = lab.run_backtest("TEST", cfg, params={"fast": 20}, bars=make_bars([1.0, 2.0, 3.0]))
    assert res.params == {} and info["ignored_params"] == {"fast": 20}


# ---------------------------------------------------------------------------
# Eingabefehler
# ---------------------------------------------------------------------------
def test_invalid_inputs():
    bars = make_bars([100.0, 101.0, 102.0])
    for bad in ([1, 0.5, 1], [1, np.nan, 1], [1, 2, 1], [1, 1]):
        with pytest.raises(ValueError):
            lab.lab_backtest(bars, np.asarray(bad, dtype=float), PLAIN, NOCOST)
    with pytest.raises(ValueError):
        lab.lab_backtest(bars, np.ones((1, 3)), PLAIN, NOCOST)
    for start, end in ((2, 1), (-1, 3), (0, 4), (3, 3)):
        with pytest.raises(ValueError):
            lab.lab_backtest(bars, np.ones(3), PLAIN, NOCOST, start, end)
    with pytest.raises(DataError):
        lab.lab_backtest(bars, np.ones(3), PLAIN, NOCOST, 2, 3)  # nur 1 Bar
    with pytest.raises(ValueError):
        lab.lab_backtest(bars, np.ones(3), LabConfig(size_frac=1.5), NOCOST)
    with pytest.raises(ValueError):
        lab.lab_backtest(bars, np.ones(3), LabConfig(capital=0.0), NOCOST)


# ---------------------------------------------------------------------------
# Ausgabe + Determinismus
# ---------------------------------------------------------------------------
def test_format_result_layout():
    cfg = Config()
    cfg.lab = LabConfig(capital=1000.0, leverage=1.0, size_frac=1.0)
    res = run([100.0, 105.0, 110.0, 110.0, 115.0, 120.0, 120.0, 125.0], [1, 1, 0, -1, -1, 0, 1, 1])
    text = lab.format_result(res, "TEST", cfg)
    _ascii(text)
    lines = text.splitlines()
    assert lines[0] == "=== Lab-Backtest TEST ==="
    idx = [next(i for i, ln in enumerate(lines) if ln.startswith(lbl)) for lbl in LABELS]
    assert idx == sorted(idx)  # feste Reihenfolge der 7 Kennzahlen
    assert "Gesamtreturn         4.17 %" in lines
    assert "Win-Rate             50.00 % (1 von 2)" in lines
    assert "Geschlossene Trades  2" in lines
    assert "Gezahlte Fees        0.00 (Fee 0.00 + Slippage 0.00)" in lines
    assert "Liquidation          nein" in lines
    for word in ("Quelle", "Timeframe", "Strategie", "Params", "Fenster", "Kapital", "Hebel",
                 "Groesse", "Kosten", "Endequity", "Offene Position", "Funding"):
        assert any(ln.startswith(word) for ln in lines), word


def test_format_result_liquidation_and_no_minus_zero():
    lab_cfg = LabConfig(capital=1000.0, leverage=2.0, size_frac=1.0)
    res = run([100.0, 100.0, 40.0, 50.0], [1, 1, 1, 1], lab_cfg=lab_cfg)
    text = lab.format_result(res, "X", Config())
    assert "Liquidation          ja, 2024-01-03 00:00" in text
    assert "Gesamtreturn         -100.00 %" in text
    assert "-0.00" not in text
    assert lab._num(-1e-9) == "0.00" and lab._num(-0.004) == "0.00" and lab._num(-0.005) == "-0.01"


def test_determinism_same_text_twice(tmp_path):
    cfg = Config()
    cfg.paths.root = tmp_path
    cfg.data.source = "synthetic"
    cfg.data.synthetic_edge = 0.5
    r1, _b1, _ = lab.run_backtest("BTC", cfg)
    r2, _b2, _ = lab.run_backtest("BTC", cfg)
    t1, t2 = lab.format_result(r1, "BTC", cfg), lab.format_result(r2, "BTC", cfg)
    assert t1 == t2
    assert r1.equity.tobytes() == r2.equity.tobytes()
    _ascii(t1)
    for lbl in LABELS:
        assert lbl in t1


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def test_cli_backtest_synthetic(tmp_path, capsys):
    argv = ["backtest", "--source", "synthetic", "--synthetic", "0.5", "--strategy", "hold",
            "--root", str(tmp_path)]
    assert cli.main(argv) == 0
    cap = capsys.readouterr()
    _ascii(cap.out + cap.err)
    for lbl in LABELS:
        assert lbl in cap.out, lbl
    assert "Fees" in cap.out and "Endequity" in cap.out and "synthetic" in cap.out
    assert "kommt in Phase" not in cap.out
    assert cli.main(argv) == 0
    assert capsys.readouterr().out == cap.out  # zweimal gleicher Aufruf = identischer Text


def test_cli_backtest_options(tmp_path, capsys):
    argv = ["backtest", "--symbols", "BTC", "ETH", "--synthetic", "0.5", "--months", "3",
            "--capital", "500", "--leverage", "1", "--size", "0.5", "--params", "fast=20",
            "--root", str(tmp_path)]
    assert cli.main(argv) == 0
    out = capsys.readouterr().out
    assert "--params fast=20 wird ignoriert" in out
    assert "=== Lab-Backtest BTC ===" in out and "=== Lab-Backtest ETH ===" in out
    assert "letzte 3 Monate" in out and "Kapital              500.00" in out
    assert "Hebel                1.00x" in out and "Groesse              50.00 %" in out


def test_cli_unknown_strategy_exit_1(tmp_path, capsys):
    assert cli.main(["backtest", "--source", "synthetic", "--strategy", "nope",
                     "--root", str(tmp_path)]) == 1
    cap = capsys.readouterr()
    assert "Strategie 'nope' unbekannt" in cap.err
    for name in ("hold", "ema_cross", "donchian", "rsi_revert", "zscore_revert", "tsmom"):
        assert name in cap.err
    assert "Phase 3" not in cap.err
    assert "Traceback" not in cap.err
    _ascii(cap.out + cap.err)


def test_cli_backtest_csv_too_short_window_dataerror(tmp_path, capsys):
    # CSV mit grosser Luecke: im Fenster liegt nur 1 Bar -> DataError, Exit 1, kein Traceback
    p = tmp_path / "x.csv"
    p.write_text("t,o,h,l,c\n2020-01-01,1,1,1,1\n2020-01-02,1,1,1,1\n2025-01-01,1,1,1,1\n",
                 encoding="utf-8")
    assert cli.main(["backtest", "--csv", str(p), "--tf", "1d", "--months", "1",
                     "--root", str(tmp_path)]) == 1
    cap = capsys.readouterr()
    assert "FEHLER" in cap.err and "mindestens 2" in cap.err
    assert "Traceback" not in cap.err
