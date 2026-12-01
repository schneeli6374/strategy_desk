"""Tests fuer split.py (SPEC §6 Datenaufteilung): Entwicklungsfenster vs. Walk-forward.

Kernpunkt: Gate 1 + 2 bekommen nur dev_bars(bars, split) - ein NEUES Bars-Objekt aus
df.iloc[:D]. Preise ab Index D (inkl. close[D]) duerfen die Ergebnisse von Gate 1 und
Gate 2 nicht veraendern. Der Test mit dem echten gates-Modul wird uebersprungen,
solange strategy_desk.gates noch nicht existiert.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from strategy_desk.config import Config, tf_ms
from strategy_desk.data import Bars, make_synthetic
from strategy_desk.net import DataError
from strategy_desk.split import INSUFFICIENT_PREFIX, InsufficientData, Split, dev_bars, split_dev_wf

BARS_PER_DAY_4H = 6


def _bars(n=12000, tf="4h", seed=7, edge=None, start=None, symbol="BTC"):
    return Bars(make_synthetic(tf, n, seed, edge, start=start), symbol, tf, "synthetic",
                {"notice": "Test", "path": "x.csv"})


def _bars_from_times(times, tf="4h"):
    n = len(times)
    close = 100.0 * np.exp(np.cumsum(np.full(n, 0.001)))
    df = pd.DataFrame({"open": close, "high": close * 1.01, "low": close * 0.99, "close": close,
                       "volume": np.ones(n)}, index=pd.DatetimeIndex(times, name="t"))
    return Bars(df, "BTC", tf, "csv")


def _shift_prices_from(bars, D, seed=99):
    """Kopie der Bars, in der alle OHLC-Werte ab Index D (inkl. close[D]) veraendert sind."""
    df = bars.df.copy()
    rng = np.random.default_rng(seed)
    factor = np.exp(rng.normal(0.0, 0.05, size=len(df) - D)) * 1.3
    for col in ("open", "high", "low", "close"):
        vals = df[col].to_numpy(dtype=np.float64).copy()
        vals[D:] = vals[D:] * factor
        df[col] = vals
    vol = df["volume"].to_numpy(dtype=np.float64).copy()
    vol[D:] = vol[D:] * 7.0
    df["volume"] = vol
    return Bars(df, bars.symbol, bars.tf, bars.source)


# ---------------------------------------------------------------------------
# split_dev_wf
# ---------------------------------------------------------------------------
def test_split_standard_synthetic_4y_dev():
    bars = _bars()  # 12000 x 4h ~ 5.5 Jahre, lueckenlos
    sp = split_dev_wf(bars, 1460, 365)
    assert isinstance(sp, Split)
    D = 1460 * BARS_PER_DAY_4H
    t = bars.df.index
    assert sp.n_total == 12000 and sp.dev_end == D == sp.n_dev and sp.n_wf == 12000 - D
    assert sp.dev_start_time == t[0] and sp.dev_end_time == t[D - 1]
    assert sp.wf_start_time == t[D] and sp.wf_end_time == t[-1]
    # D = erster Index mit Zeit >= t0 + 1460 Tage
    assert t[D] >= t[0] + pd.Timedelta(days=1460) > t[D - 1]
    assert sp.dev_days == pytest.approx(1460.0) and sp.wf_days == pytest.approx((12000 - D) / 6.0)
    assert (sp.train_days, sp.wf_min_days) == (1460.0, 365.0)


def test_split_definition_first_index_at_or_after_threshold():
    t0 = pd.Timestamp("2021-01-01", tz="UTC")
    step = pd.Timedelta(hours=4)
    # lueckenlos: Zeitpunkt t0 + 10 Tage existiert genau -> D ist dieser Index
    times = pd.DatetimeIndex([t0 + i * step for i in range(200)])
    sp = split_dev_wf(_bars_from_times(times), 10, 1)
    assert sp.dev_end == 60 and times[60] == t0 + pd.Timedelta(days=10)
    # Luecke ueber die Schwelle: D = erster Index NACH der Luecke
    gap = [t0 + i * step for i in range(55)] + [t0 + i * step for i in range(70, 200)]
    times2 = pd.DatetimeIndex(gap)
    sp2 = split_dev_wf(_bars_from_times(times2), 10, 1)
    assert sp2.dev_end == 55 and times2[55] == t0 + 70 * step
    assert sp2.dev_end_time == t0 + 54 * step
    # Tage = von den Bars ueberdeckte Zeit (inkl. letzter Bar-Laenge)
    assert sp2.dev_days == pytest.approx(55 * 4 / 24.0)
    assert sp2.wf_days == pytest.approx((199 - 70 + 1) * 4 / 24.0)
    # float-Tage erlaubt
    sp3 = split_dev_wf(_bars_from_times(times), 2.5, 1)
    assert sp3.dev_end == 15


def test_split_does_not_modify_bars():
    bars = _bars(n=3000)
    before = bars.df.copy()
    bars.cache[("x",)] = 1
    split_dev_wf(bars, 365, 30)
    pd.testing.assert_frame_equal(bars.df, before)
    assert bars.cache == {("x",): 1}


def test_split_too_short_insufficient():
    bars = _bars(n=1460 * BARS_PER_DAY_4H)  # genau 1460 Tage: kein einziger WF-Bar
    with pytest.raises(InsufficientData) as ei:
        split_dev_wf(bars, 1460, 365)
    msg = str(ei.value)
    assert msg.startswith("insufficient_data:")
    assert "1460" in msg and "365" in msg and "Tage" in msg
    assert isinstance(ei.value, DataError)
    msg.encode("ascii")
    # deutlich kuerzer
    with pytest.raises(InsufficientData):
        split_dev_wf(_bars(n=500), 1460, 365)


def test_split_wf_minimum_boundary():
    D = 100 * BARS_PER_DAY_4H
    # WF genau 30 Tage -> ok
    sp = split_dev_wf(_bars(n=D + 30 * BARS_PER_DAY_4H), 100, 30)
    assert sp.wf_days == pytest.approx(30.0) and sp.n_wf == 180
    # ein Bar weniger -> insufficient_data
    with pytest.raises(InsufficientData) as ei:
        split_dev_wf(_bars(n=D + 30 * BARS_PER_DAY_4H - 1), 100, 30)
    msg = str(ei.value)
    assert msg.startswith(INSUFFICIENT_PREFIX) and "Walk-forward" in msg and "29.8 Tage" in msg
    assert "< 30 Tage" in msg
    # wf_min_days = 0: ein einziger WF-Bar reicht
    sp0 = split_dev_wf(_bars(n=D + 1), 100, 0)
    assert sp0.n_wf == 1


def test_split_standard_config_needs_one_year_wf():
    cfg = Config()
    n_ok = (cfg.train_days + cfg.gates.wf_min_days) * BARS_PER_DAY_4H
    assert split_dev_wf(_bars(n=n_ok), cfg.train_days, cfg.gates.wf_min_days).wf_days == pytest.approx(365.0)
    with pytest.raises(InsufficientData):
        split_dev_wf(_bars(n=n_ok - 1), cfg.train_days, cfg.gates.wf_min_days)


def test_split_empty_and_tiny_dev():
    empty = Bars(make_synthetic("4h", 10, 1).iloc[:0], "BTC", "4h", "synthetic")
    with pytest.raises(InsufficientData, match="keine Bars"):
        split_dev_wf(empty, 10, 1)
    # train_days kleiner als eine Bar -> Entwicklungsfenster mit 1 Bar -> insufficient_data
    with pytest.raises(InsufficientData, match="Entwicklungsfenster hat nur 1 Bar"):
        split_dev_wf(_bars(n=100), 0.1, 0)


@pytest.mark.parametrize("bad", [0, -1, float("nan"), float("inf"), True, "1460", None])
def test_split_invalid_train_days(bad):
    with pytest.raises(ValueError):
        split_dev_wf(_bars(n=100), bad, 1)


@pytest.mark.parametrize("bad", [-1, float("nan"), False, "x"])
def test_split_invalid_wf_min_days(bad):
    with pytest.raises(ValueError):
        split_dev_wf(_bars(n=100), 1, bad)


def test_split_unsorted_index_rejected():
    t0 = pd.Timestamp("2021-01-01", tz="UTC")
    times = [t0 + pd.Timedelta(hours=4 * i) for i in range(50)]
    times[10], times[11] = times[11], times[10]
    with pytest.raises(DataError, match="aufsteigend"):
        split_dev_wf(_bars_from_times(pd.DatetimeIndex(times)), 2, 1)
    dup = [t0 + pd.Timedelta(hours=4 * i) for i in range(50)]
    dup[11] = dup[10]
    with pytest.raises(DataError, match="aufsteigend"):
        split_dev_wf(_bars_from_times(pd.DatetimeIndex(dup)), 2, 1)


def test_insufficient_data_prefix():
    e = InsufficientData("zu kurz")
    assert str(e) == "insufficient_data: zu kurz" and e.detail == "zu kurz"
    e2 = InsufficientData("insufficient_data: schon da")
    assert str(e2) == "insufficient_data: schon da" and e2.detail == "schon da"
    assert issubclass(InsufficientData, DataError)


# ---------------------------------------------------------------------------
# dev_bars
# ---------------------------------------------------------------------------
def test_dev_bars_is_new_object_with_only_dev_rows():
    bars = _bars(n=3000)
    bars.cache[("ema", 10)] = np.zeros(3)
    sp = split_dev_wf(bars, 365, 30)
    D = sp.dev_end
    dev = dev_bars(bars, sp)
    assert isinstance(dev, Bars) and dev is not bars and dev.df is not bars.df
    assert len(dev) == D and dev.df.index[-1] == sp.dev_end_time
    pd.testing.assert_frame_equal(dev.df, bars.df.iloc[:D])
    assert (dev.symbol, dev.tf, dev.source) == (bars.symbol, bars.tf, bars.source)
    assert dev.cache == {} and dev.cache is not bars.cache
    assert dev.meta["role"] == "dev"
    assert dev.meta.get("notice") is None and dev.meta.get("path") is None
    for col in ("open", "high", "low", "close", "volume"):
        assert not np.shares_memory(dev.df[col].to_numpy(), bars.df[col].to_numpy())
    # der WF-Bereich ist technisch unsichtbar: close[D] gibt es im dev-Objekt nicht
    assert sp.wf_start_time not in dev.df.index
    assert len(dev.close) == D


def test_dev_bars_deep_copy_independent_of_original():
    bars = _bars(n=3000)
    sp = split_dev_wf(bars, 365, 30)
    dev = dev_bars(bars, sp)
    snapshot = dev.df.copy()
    # Original nachtraeglich veraendern (neues df, aber auch in-place) -> dev bleibt gleich
    bars.df.iloc[0, bars.df.columns.get_loc("close")] = 1.0
    bars.df = bars.df * 2.0
    pd.testing.assert_frame_equal(dev.df, snapshot)


def test_dev_bars_ignores_prices_from_D_including_close_D():
    bars = _bars(n=3000, edge=0.5)
    sp = split_dev_wf(bars, 365, 30)
    D = sp.dev_end
    other = _shift_prices_from(bars, D)
    assert other.close[D] != bars.close[D]
    sp2 = split_dev_wf(other, 365, 30)
    assert sp2 == sp
    pd.testing.assert_frame_equal(dev_bars(other, sp2).df, dev_bars(bars, sp).df)


def test_dev_bars_mismatch_rejected():
    bars = _bars(n=3000)
    sp = split_dev_wf(bars, 365, 30)
    with pytest.raises(ValueError, match="passt nicht"):
        dev_bars(_bars(n=2999), sp)
    shifted = _bars(n=3000, start="2015-01-01")
    with pytest.raises(ValueError, match="passt nicht"):
        dev_bars(shifted, sp)


# ---------------------------------------------------------------------------
# echtes gates-Modul: Preise ab D veraendern Gate 1 und Gate 2 nicht
# ---------------------------------------------------------------------------
def _gate_cfg():
    cfg = Config()
    cfg.train_days = 200
    cfg.gates.wf_min_days = 30
    cfg.perm2 = 19
    cfg.gates.g2_alpha = 0.1   # 1/(1+19) = 0.05 < 0.1 -> bestehbar
    cfg.gates.chunk_size = 10
    cfg.workers = 1
    return cfg.validate()


def _gate_signature(g):
    m = dict(g.metrics)
    pv = None if g.perm_values is None else np.asarray(g.perm_values, dtype=np.float64).tolist()
    return (g.gate, g.passed, g.reason, sorted(m.items()), g.p_value, pv, g.n_perm, g.n_perm_done,
            g.early_stopped, g.chosen_params)


def test_gates_1_2_unaffected_by_prices_from_D():
    gates = pytest.importorskip("strategy_desk.gates")
    from strategy_desk import strategies

    cfg = _gate_cfg()
    tpl = strategies.get("tsmom")
    bars = _bars(n=(200 + 60) * BARS_PER_DAY_4H, edge=0.5, seed=11)
    sp = split_dev_wf(bars, cfg.train_days, cfg.gates.wf_min_days)
    D = sp.dev_end
    other = _shift_prices_from(bars, D, seed=5)
    assert other.close[D] != bars.close[D] and other.close[-1] != bars.close[-1]
    sp2 = split_dev_wf(other, cfg.train_days, cfg.gates.wf_min_days)
    assert sp2 == sp

    g1a = gates.gate1(dev_bars(bars, sp), tpl, cfg)
    g1b = gates.gate1(dev_bars(other, sp2), tpl, cfg)
    assert _gate_signature(g1a) == _gate_signature(g1b)
    g2a = gates.gate2(dev_bars(bars, sp), tpl, cfg, progress=False)
    g2b = gates.gate2(dev_bars(other, sp2), tpl, cfg, progress=False)
    assert g2a.n_perm_done > 0
    assert _gate_signature(g2a) == _gate_signature(g2b)

    # Gegenprobe (Test ist nicht blind): ein Preis VOR D aendert Gate 1
    df = bars.df.copy()
    k = D // 2
    vals = df["close"].to_numpy(dtype=np.float64).copy()
    vals[k] *= 1.05
    df["close"] = vals
    df["high"] = np.maximum(df["high"].to_numpy(), vals)
    changed = Bars(df, bars.symbol, bars.tf, bars.source)
    g1c = gates.gate1(dev_bars(changed, split_dev_wf(changed, cfg.train_days, cfg.gates.wf_min_days)), tpl, cfg)
    assert _gate_signature(g1c) != _gate_signature(g1a)
