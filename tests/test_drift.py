"""Tests fuer drift.py (Drift-Kill, SPEC 9 / Vertrag Phase 7a)."""
from __future__ import annotations

import math

import numpy as np
import pytest

from strategy_desk import drift, engine, metrics
from strategy_desk.config import EngineConfig, PaperConfig
from strategy_desk.net import DataError

PC = PaperConfig()
WF = {"mean": 0.001, "std": 0.01, "max_drawdown": 0.10}


def _series(n=400, seed=7):
    rng = np.random.default_rng(seed)
    close = 100.0 * np.exp(np.cumsum(rng.normal(0.0, 0.02, n)))
    pos = rng.choice([-1.0, 0.0, 1.0], size=n)
    pos[:3] = [1.0, -1.0, 0.0]  # Flip direkt am Anfang
    return close, pos


@pytest.mark.parametrize("tf", ["1h", "4h", "1d"])
def test_unit_return_step_equals_engine_whole_series(tf):
    ecfg = EngineConfig()
    close, pos = _series()
    ref = engine.unit_returns(close, pos, ecfg, tf)
    steps = []
    for t in range(len(close) - 1):
        prevprev = pos[t - 1] if t > 0 else 0.0  # pos[-1] := 0 wie in der Engine
        steps.append(drift.unit_return_step(close[t], close[t + 1], pos[t], prevprev, ecfg, tf))
    steps = np.asarray(steps)
    assert steps.shape == ref[:-1].shape
    assert np.array_equal(steps, ref[:-1])  # bitgleich (r[n-1] hat keine Folgebar)
    np.testing.assert_allclose(steps, ref[:-1], rtol=1e-15, atol=0.0)


def test_unit_return_step_formula_and_costs():
    ecfg = EngineConfig(fee_bp=4.5, slippage_bp=2.0, funding_bp_8h=1.0)
    c = ecfg.cost_per_side
    f = ecfg.funding_per_bar("4h")
    r = drift.unit_return_step(100.0, 110.0, 1, -1, ecfg, "4h")  # Flip = 2 Seiten
    assert r == pytest.approx(math.log(1.1) - 2 * c - f, rel=1e-15)
    r = drift.unit_return_step(100.0, 90.0, -1, -1, ecfg, "4h")  # Short erhaelt Funding
    assert r == pytest.approx(-math.log(0.9) + f, rel=1e-15)
    assert drift.unit_return_step(100.0, 90.0, 0, 1, ecfg, "4h") == pytest.approx(-c, rel=1e-15)
    r0 = drift.unit_return_step(100.0, 90.0, 0, 0, ecfg, "4h")
    assert r0 == 0.0 and math.copysign(1.0, r0) == 1.0  # -0.0 -> +0.0 wie Engine


def test_unit_return_step_invalid_inputs():
    ecfg = EngineConfig()
    with pytest.raises(DataError):
        drift.unit_return_step(0.0, 100.0, 1, 0, ecfg, "4h")
    with pytest.raises(DataError):
        drift.unit_return_step(100.0, float("nan"), 1, 0, ecfg, "4h")
    with pytest.raises(ValueError):
        drift.unit_return_step(100.0, 101.0, 0.5, 0, ecfg, "4h")
    with pytest.raises(ValueError):
        drift.unit_return_step(100.0, 101.0, True, 0, ecfg, "4h")
    with pytest.raises(ValueError):
        drift.unit_return_step(100.0, 101.0, 1, 0, ecfg, "3h")


def test_drift_z_formula_and_none_cases():
    r = [0.01, -0.02, 0.005, 0.0]
    n = len(r)
    expected = (np.mean(r) - 0.001) / (0.01 / math.sqrt(n))
    assert drift.drift_z(r, 0.001, 0.01) == pytest.approx(expected, rel=1e-15)
    assert drift.drift_z([{"close_utc": "x", "r": v} for v in r], 0.001, 0.01) == pytest.approx(expected)
    assert drift.drift_z([], 0.001, 0.01) is None
    assert drift.drift_z(r, 0.001, 0.0) is None
    assert drift.drift_z(r, 0.001, -1.0) is None
    assert drift.drift_z(r, 0.001, float("nan")) is None
    assert drift.drift_z(r, None, 0.01) is None


def test_paper_drawdown_matches_metrics():
    close, pos = _series()
    r = engine.unit_returns(close, pos, EngineConfig(), "4h")
    assert drift.paper_drawdown(r) == float(metrics.max_drawdown(r))
    assert drift.paper_drawdown([]) == 0.0
    assert drift.paper_drawdown([0.01, 0.02]) == 0.0
    # Start 1.0 zaehlt als Hoch: erster Verlust ist schon Drawdown
    assert drift.paper_drawdown([math.log(0.8)]) == pytest.approx(0.2, rel=1e-12)
    eq = np.exp(np.cumsum(r))
    peak = np.maximum.accumulate(np.concatenate([[1.0], eq]))[1:]
    assert drift.paper_drawdown(r) == pytest.approx(float(np.max(1.0 - eq / peak)), rel=1e-9)


def _returns_for_z(z, n, wf=WF):
    """n identische Returns, deren Drift-z genau z ist (bis auf Rundung)."""
    m = wf["mean"] + z * wf["std"] / math.sqrt(n)
    return [m] * n


def test_check_z_kill_strictly_below_threshold():
    pc = PaperConfig(drift_min_bars=16, drift_z_kill=-3.0)
    wf = {"mean": 0.0, "std": 1.0, "max_drawdown": 1.0}  # DD-Regel greift hier nicht (Grenze 150 %)
    # n = 16 -> std/sqrt(n) = 0.25, mean = -0.75: z = -3.0 exakt (binaer darstellbar)
    res = drift.check([-0.75] * 16, wf, pc)
    assert res.z == -3.0 and res.n == 16
    assert res.kill is False  # z == -3 ist kein Kill (strikt <)
    assert "z=-3.00 >= -3.00" in res.reason
    below = np.nextafter(-0.75, -1.0)
    res = drift.check([below] * 16, wf, pc)
    assert res.z < -3.0 and res.kill is True
    assert res.reason.startswith("z=-3.00000000000")  # volle Genauigkeit knapp unter der Schwelle
    res = drift.check([-0.80] * 16, wf, pc)
    assert res.kill is True and res.reason.startswith("z=-3.20 < -3.00 (n=16 Paper-Bars")


def test_check_no_z_kill_below_min_bars():
    pc = PaperConfig(drift_min_bars=20)
    wf = {"mean": 0.001, "std": 0.01, "max_drawdown": 1.0}
    r = _returns_for_z(-10.0, 19, wf)
    res = drift.check(r, wf, pc)
    assert res.n == 19 and res.z < -9 and res.kill is False
    assert "erst 19 von 20" in res.reason
    res = drift.check(_returns_for_z(-10.0, 20, wf), wf, pc)
    assert res.kill is True


def test_check_dd_kill_independent_of_n():
    pc = PaperConfig(drift_min_bars=20, drift_dd_factor=1.5)
    wf = {"mean": 0.0, "std": 1.0, "max_drawdown": 0.10}
    res = drift.check([math.log(0.84)], wf, pc)  # DD 16 % > 15 %, nur 1 Bar
    assert res.n == 1 and res.kill is True
    assert res.dd == pytest.approx(0.16)
    assert "Paper-Drawdown 16.00% > 1.50 x WF-Max-DD 10.00% = 15.00%" in res.reason
    res = drift.check([math.log(0.86)], wf, pc)  # 14 % <= 15 %
    assert res.kill is False
    assert res.reason.startswith("kein Kill")


def test_check_missing_wf_values_never_kill():
    crash = [math.log(0.5)] * 30  # riesiger Verlust, n gross
    for wf in ({}, None, {"mean": None, "std": None, "max_drawdown": None},
               {"mean": float("nan"), "std": "x", "max_drawdown": float("inf")}):
        res = drift.check(crash, wf, PC)
        assert res.kill is False and res.z is None
        assert "WF-Kennzahlen fehlen" in res.reason
        assert res.dd > 0.99 and res.n == 30
    # std fehlt, DD-Regel greift trotzdem
    res = drift.check(crash, {"mean": 0.0, "max_drawdown": 0.1}, PC)
    assert res.kill is True and res.z is None
    assert "WF-Kennzahlen fehlen (std)" in res.reason
    # std <= 0 -> kein z, max_drawdown 0 -> keine DD-Regel
    res = drift.check(crash, {"mean": 0.0, "std": 0.0, "max_drawdown": 0.0}, PC)
    assert res.kill is False and res.z is None
    assert "WF-Kennzahlen fehlen/ungueltig" in res.reason
    assert "keine Drawdown-Regel" in res.reason


def test_check_ok_case_and_empty():
    res = drift.check(_returns_for_z(0.5, 40), WF, PC)
    assert res.kill is False and res.z == pytest.approx(0.5)
    assert res.reason.startswith("kein Kill")
    res = drift.check([], WF, PC)
    assert res == drift.DriftResult(kill=False, z=None, dd=0.0, n=0, reason=res.reason)
    with pytest.raises(DataError):
        drift.check([0.01, float("nan")], WF, PC)
    with pytest.raises(DataError):
        drift.check([{"close_utc": "x"}], WF, PC)


def test_alarm_text_ascii_and_prominent():
    wf = {"mean": 0.0, "std": 0.01, "max_drawdown": 0.01}
    res = drift.check([-0.00684] * 25, wf, PC)  # z = -3.42 und DD-Kill
    assert res.kill
    text = drift.alarm_text("BTC tsmom ä", res)
    text.encode("ascii")
    lines = text.splitlines()
    assert len(lines) >= 5
    assert lines[1].startswith("!!! DRIFT-KILL BTC tsmom ?: z=-3.42 < -3.00")
    assert all(l.startswith("!!!") for l in lines)
    assert any("Paper-Drawdown" in l and "WF-Max-DD" in l for l in lines)
    ok = drift.check([0.0] * 5, WF, PC)
    info = drift.alarm_text("X", ok)
    assert "!!!" not in info and "kein Kill" in info
