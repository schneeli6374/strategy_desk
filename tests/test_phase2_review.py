"""Regressionstests zu den Funden des Phase-2-Reviews."""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from strategy_desk import cli, data, indicators, lab
from strategy_desk.config import Config, EngineConfig, LabConfig


def _bars(closes, tf="4h"):
    idx = pd.date_range("2024-01-01", periods=len(closes), freq="4h", tz="UTC", name="t")
    c = np.asarray(closes, dtype=float)
    df = pd.DataFrame({"open": c, "high": c * 1.01, "low": c * 0.99, "close": c, "volume": 1.0}, index=idx)
    return data.Bars(df, "TEST", tf, "test")


# ---- Klein 1: NaN/inf in Kosten oder Kapital -> klare Fehlermeldung, nie Schein-Liquidation
@pytest.mark.parametrize("item", [
    "engine.fee_bp=nan", "engine.slippage_bp=nan", "engine.funding_bp_8h=nan", "engine.fee_bp=inf",
    "lab.capital=nan", "lab.leverage=inf",
])
def test_cli_rejects_non_finite(tmp_path, capsys, item):
    code = cli.main(["backtest", "--source", "synthetic", "--synthetic", "0.5", "--root", str(tmp_path),
                     "--set", item])
    cap = capsys.readouterr()
    assert code == 1 and "endliche Zahl" in cap.err and "Traceback" not in cap.err
    assert "Liquidation" not in cap.out


def test_lab_backtest_rejects_nan_costs_directly():
    b = _bars([100.0, 101.0, 102.0])
    with pytest.raises(ValueError):
        lab.lab_backtest(b, np.ones(3), LabConfig(), EngineConfig(fee_bp=float("nan")))
    with pytest.raises(ValueError):
        lab.lab_backtest(b, np.ones(3), LabConfig(), EngineConfig(funding_bp_8h=float("inf")))


def test_huge_notional_is_error_not_liquidation():
    b = _bars([100.0, 101.0, 102.0])
    with pytest.raises(ValueError):
        lab.lab_backtest(b, np.ones(3), LabConfig(capital=1e308, leverage=1e10, size_frac=1.0), EngineConfig())


# ---- Klein 2: Fees nie hoeher als tatsaechlich abgezogen
def test_fees_never_exceed_capital_lost():
    b = _bars([100.0, 99.0, 101.0, 98.0, 102.0])
    res = lab.lab_backtest(b, np.array([1, -1, 1, -1, 1.0]), LabConfig(capital=1000.0, leverage=5000.0),
                           EngineConfig())
    assert res.final_equity >= 0.0
    assert res.fees_paid <= 1000.0 + 1e-9
    assert math.isclose(res.fee_part + res.slippage_part, res.fees_paid, rel_tol=1e-12)


# ---- Klein 3: absurdes --months -> klare Meldung
def test_months_too_large(tmp_path, capsys):
    assert cli.main(["backtest", "--source", "synthetic", "--months", "100000", "--root", str(tmp_path)]) == 1
    err = capsys.readouterr().err
    assert "--months" in err and "Traceback" not in err
    with pytest.raises(ValueError):
        lab.window_slice(_bars([1.0, 2.0, 3.0]), 10 ** 9)


# ---- Hinweis Cache: neue Daten im Bars-Objekt -> Indikator-Cache wird geleert
def test_replacing_df_clears_indicator_cache():
    b = _bars(np.linspace(100, 150, 50))
    first = indicators.ema(b, 5)
    assert b.cache
    b.df = _bars(np.linspace(200, 100, 30)).df
    assert not b.cache
    second = indicators.ema(b, 5)
    assert len(second) == 30 and second is not first
    assert np.allclose(second[4:], indicators.ema_arr(b.close, 5)[4:])
