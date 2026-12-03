"""Tests der Paper-Engine (strategy_desk/paper.py, Phase 7a).

Daten ausschliesslich ueber einen injizierten bars_provider (handgebaute Serien, kein Netz).
Test-Template "sigvol": die Zielposition steht im volume der Bar (1/2/3 -> -1/0/+1) - damit
sind Signale exakt steuerbar und trotzdem kausal (pos[t] haengt nur von Bar t ab).
"""
from __future__ import annotations

import ast
import json
import subprocess
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from strategy_desk import config as config_mod
from strategy_desk import engine, nightly, paper, strategies
from strategy_desk import sweep as sweep_mod
from strategy_desk.config import Config
from strategy_desk.data import Bars, make_synthetic
from strategy_desk.net import DataError
from strategy_desk.strategies.base import Template

ROOT = Path(__file__).resolve().parent.parent
T0 = datetime(2026, 1, 1, tzinfo=timezone.utc)
APPROX = dict(rel=1e-12, abs=1e-9)


def _sig_positions(bars, params):
    return np.clip(np.round(bars.volume) - 2.0, -1.0, 1.0) + 0.0


SIG = Template(name="sigvol", axes={"k": (1, 2, 3)}, defaults={"k": 1}, positions=_sig_positions,
               edge="Test", who_loses="Test")


@pytest.fixture(autouse=True)
def _sig_template(monkeypatch):
    monkeypatch.setitem(strategies.REGISTRY, "sigvol", SIG)


@pytest.fixture
def cfg(tmp_path):
    return make_cfg(tmp_path)


def make_cfg(root) -> Config:
    c = Config()
    c.paths.root = Path(root)
    c.paper.reopt_min_days = 100000  # Re-Optimierung hier immer "uebersprungen"
    return c


def make_bars(closes, signals=None, *, symbol="BTC", tf="4h", start=T0):
    n = len(closes)
    step = pd.Timedelta(hours=config_mod.tf_hours(tf))
    idx = pd.DatetimeIndex([pd.Timestamp(start) + k * step for k in range(n)], name="t")
    c = np.asarray(closes, dtype=float)
    s = np.zeros(n) if signals is None else np.asarray(signals, dtype=float)
    df = pd.DataFrame({"open": c, "high": c, "low": c, "close": c, "volume": s + 2.0}, index=idx)
    return Bars(df, symbol, tf, "synthetic")


def tc(i, tf_h=4, start=T0):
    """T_close der Bar i."""
    return start + timedelta(hours=tf_h * (i + 1))


def iso(dt):
    return dt.strftime("%Y-%m-%dT%H:%M:%SZ")


class Provider:
    def __init__(self, data):
        self.data = dict(data)
        self.calls = []

    def __call__(self, st, cfg):
        self.calls.append(st["id"])
        v = self.data[st["symbol"]]
        if isinstance(v, Exception):
            raise v
        return v


def entry(sid, symbol, *, template="sigvol", params=None, stage="paper", tf="4h", axes=None, wf=None):
    return {"id": sid, "symbol": symbol, "template": template, "params": params or {"k": 1}, "tf": tf,
            "source": "synthetic", "idea": {"id": "i01", "edge": "", "who_loses": "", "axes": axes or {},
                                            "source": None},
            "stage": stage, "stage_since_utc": "2026-01-01T00:00:00Z", "history": [], "wf": wf or {}}


def write_desk(cfg, entries):
    nightly.save_desk(cfg, {"schema": 1, "updated_utc": None, "strategies": {e["id"]: e for e in entries}})


def tick(cfg, prov, now, alarms=None):
    return paper.run_tick(cfg, bars_provider=prov, now=now, alarm=(alarms.append if alarms is not None else
                                                                   (lambda _t: None)))


def ledger(cfg, sid):
    return json.loads(paper.ledger_path(cfg, sid).read_text(encoding="utf-8"))


def snapshot(root):
    return {p.relative_to(root).as_posix(): p.read_bytes() for p in Path(root).rglob("*") if p.is_file()}


def check_invariants(cfg, res=None):
    """capital + Summe realized + Summe unrealisiert == Equity; Trades konsistent mit realized."""
    pf = json.loads(paper.portfolio_path(cfg).read_text(encoding="utf-8"))
    leds = [json.loads(p.read_text(encoding="utf-8")) for p in paper.paper_dir(cfg).glob("*.json")
            if p.name != "portfolio.json"]
    total = pf["capital"]
    for led in leds:
        pos = led["position"]
        unreal = pos["qty"] * (led["last_price"] - pos["entry_price"]) if pos else 0.0
        total += led["realized_pnl"] + unreal
        open_pnl = unreal - pos["fees"] - pos["funding"] if pos else 0.0
        assert sum(t["pnl"] for t in led["trades"]) + open_pnl == pytest.approx(led["realized_pnl"] + unreal, **APPROX)
        assert led["fees_paid"] == pytest.approx(sum(t["fees"] for t in led["trades"]) + (pos["fees"] if pos else 0.0),
                                                 **APPROX)
        assert led["funding_paid"] == pytest.approx(
            sum(t["funding"] for t in led["trades"]) + (pos["funding"] if pos else 0.0), **APPROX)
        assert led["realized_pnl"] == pytest.approx(
            sum(t["pnl"] for t in led["trades"]) - (pos["fees"] + pos["funding"] if pos else 0.0), **APPROX)
    assert paper.portfolio_equity(leds, None, pf["capital"]) == pytest.approx(total, **APPROX)
    if res is not None:
        assert res.equity == pytest.approx(total, **APPROX)
    return total


# ---------------------------------------------------------------------------
# Anlage, Rueckwaertshandel, exakte Buchhaltung
# ---------------------------------------------------------------------------
def test_first_tick_creates_ledger_without_backtrading(cfg):
    write_desk(cfg, [entry("s1", "BTC")])
    prov = Provider({"BTC": make_bars([100.0] * 12, [1] * 12)})
    res = tick(cfg, prov, tc(5))
    assert res.exit_code == 0 and res.processed_bars == 0 and res.trades_opened == 0
    led = ledger(cfg, "s1")
    assert led["last_close_utc"] == iso(tc(5)) and led["started_close_utc"] is None
    assert led["position"] is None and led["trades"] == [] and led["unit_returns"] == []
    assert led["last_reopt_close_utc"] == iso(tc(5))  # sofort (hier: uebersprungen) neu optimiert
    assert [e["type"] for e in led["events"]] == ["created", "reopt_skipped"]
    assert "nur" in led["events"][1]["text"] and "Tage" in led["events"][1]["text"]
    # naechster Tick: Einstieg erst zum Close der naechsten Bar
    res = tick(cfg, prov, tc(7))
    led = ledger(cfg, "s1")
    assert res.processed_bars == 2 and res.trades_opened == 1
    assert any("verpasste Bars" in n and "nachgeholt" in n for n in res.notes)  # aus last_tick_utc abgeleitet
    assert "kill_seen" not in json.loads(paper.portfolio_path(cfg).read_text())
    assert led["position"]["entry_close_utc"] == iso(tc(6)) and led["started_close_utc"] == iso(tc(6))


def test_fills_fees_funding_pnl_exact(cfg):
    closes = [100.0] * 6 + [102.0, 104.0, 101.0, 99.0, 100.0, 103.0]
    sig = [0] * 6 + [1, 1, -1, -1, 0, 0]
    write_desk(cfg, [entry("s1", "BTC")])
    prov = Provider({"BTC": make_bars(closes, sig)})
    tick(cfg, prov, tc(5))
    res = tick(cfg, prov, tc(11))
    # unabhaengige Nachrechnung nach den Vertragsregeln
    cps, f, cap = cfg.engine.cost_per_side, cfg.engine.funding_per_bar("4h"), cfg.paper.capital
    realized = fees_paid = funding_paid = 0.0
    pos, trades, prev = None, [], closes[5]
    for t in range(6, 12):
        c = closes[t]
        if pos:
            fund = pos["side"] * abs(pos["qty"]) * prev * f
            realized -= fund
            funding_paid += fund
            pos["funding"] += fund
        cur = pos["side"] if pos else 0
        if sig[t] != cur:
            if pos:
                fee = cps * abs(pos["qty"]) * c
                gross = pos["qty"] * (c - pos["entry"])
                realized += gross - fee
                fees_paid += fee
                trades.append((pos["side"], pos["entry"], c, pos["qty"], gross - pos["fees"] - fee - pos["funding"],
                               pos["fees"] + fee, pos["funding"]))
                pos = None
            if sig[t]:
                notional = min(0.10 * (cap + realized), 0.01 * (cap + realized) / 0.05)
                fee = cps * notional
                realized -= fee
                fees_paid += fee
                pos = {"side": sig[t], "qty": sig[t] * notional / c, "entry": c, "fees": fee, "funding": 0.0}
        prev = c
    led = ledger(cfg, "s1")
    assert led["position"] is None and len(led["trades"]) == 2 == len(trades)
    assert led["realized_pnl"] == pytest.approx(realized, **APPROX)
    assert led["fees_paid"] == pytest.approx(fees_paid, **APPROX)
    assert led["funding_paid"] == pytest.approx(funding_paid, **APPROX)
    assert funding_paid > 0  # Long zahlt (2 Bars) mehr als Short erhaelt (2 Bars, kleineres Nominal)
    for got, exp in zip(led["trades"], trades):
        side, entry_p, exit_p, qty, pnl, fees, fund = exp
        assert (got["side"], got["entry_price"], got["exit_price"]) == (side, entry_p, exit_p)
        assert got["qty"] == pytest.approx(qty, **APPROX) and got["pnl"] == pytest.approx(pnl, **APPROX)
        assert got["fees"] == pytest.approx(fees, **APPROX) and got["funding"] == pytest.approx(fund, **APPROX)
    assert led["trades"][0]["funding"] > 0 > led["trades"][1]["funding"]  # Short erhaelt Funding
    assert led["trades"][0]["entry_close_utc"] == iso(tc(6)) and led["trades"][0]["exit_close_utc"] == iso(tc(8))
    assert led["trades"][1]["qty"] < 0 and "Signal" in led["trades"][1]["reason_exit"]
    assert res.equity == pytest.approx(cap + realized, **APPROX)
    check_invariants(cfg, res)
    # Einheits-Returns = engine.unit_returns der tatsaechlichen Paper-Positionen (ab der ersten Paper-Bar)
    exp_r = engine.unit_returns(np.array(closes[6:12]), np.array(sig[6:12], dtype=float), cfg.engine, "4h")[:-1]
    assert [u["close_utc"] for u in led["unit_returns"]] == [iso(tc(t)) for t in range(6, 11)]
    assert np.allclose([u["r"] for u in led["unit_returns"]], exp_r, rtol=0, atol=1e-15)


# ---------------------------------------------------------------------------
# Idempotenz, Neustart, Teilabsturz
# ---------------------------------------------------------------------------
def _two_strats(cfg):
    cfg.paper.max_open_positions = 1
    write_desk(cfg, [entry("A|sigvol|k=1", "BTC"), entry("B|sigvol|k=1", "ETH")])
    return Provider({
        "BTC": make_bars([100, 100, 100, 100, 100, 100, 101, 103, 102, 104, 103, 105, 106],
                         [0, 0, 0, 0, 0, 0, 1, 1, 0, 0, -1, -1, 1]),
        "ETH": make_bars([50, 50, 50, 50, 50, 50, 49, 48, 50, 51, 52, 50, 49],
                         [0, 0, 0, 0, 0, 0, 1, -1, -1, 1, 1, 0, 0], symbol="ETH"),
    })


def test_idempotent_and_split_ticks_equal_one_tick(tmp_path):
    ca, cb = make_cfg(tmp_path / "a"), make_cfg(tmp_path / "b")
    pa, pb = _two_strats(ca), _two_strats(cb)
    for now in (tc(5), tc(8), tc(12)):
        tick(ca, pa, now)
    for now in (tc(5), tc(12)):
        tick(cb, pb, now)
    for sid in ("A|sigvol|k=1", "B|sigvol|k=1"):
        assert paper.ledger_path(ca, sid).read_bytes() == paper.ledger_path(cb, sid).read_bytes()
    led_b = ledger(ca, "B|sigvol|k=1")
    limits = [e for e in led_b["events"] if e["type"] == "limit"]
    assert limits and "Positionslimit (1) erreicht - kein Einstieg" in limits[0]["text"]
    pf_a = json.loads(paper.portfolio_path(ca).read_text())
    pf_b = json.loads(paper.portfolio_path(cb).read_text())
    assert pf_a["day"] == pf_b["day"] and pf_a["capital"] == pf_b["capital"]
    # zweiter Tick ohne neue Bars: keine Datei aendert sich
    before = snapshot(ca.paths.root)
    res = tick(ca, pa, tc(12) + timedelta(minutes=30))
    assert res.processed_bars == 0 and res.changed_files == [] and snapshot(ca.paths.root) == before
    check_invariants(ca)
    # Neustart: Ledger neu laden ist verlustfrei
    led = paper.load_ledger(ca, "A|sigvol|k=1")
    assert led == ledger(ca, "A|sigvol|k=1") and paper.load_ledger(ca, "fehlt") is None


def _lock_scenario(cfg):
    """1h-Bars: Einstieg 06:00, Sturz um 07:00 -> Tagesverlust-Sperre, danach Signal weiter long."""
    cfg.paper.risk_frac_capital = cfg.paper.max_risk_per_trade = cfg.paper.worst_case_move = 0.5
    write_desk(cfg, [entry("s1", "BTC", tf="1h")])
    closes = [100.0] * 6 + [90.0, 91.0, 92.0, 93.0, 94.0, 95.0]
    return Provider({"BTC": make_bars(closes, [0] * 5 + [1] * 7, tf="1h")}), (tc(4, 1), tc(6, 1), tc(9, 1))


def _limit_scenario(cfg):
    return _two_strats(cfg), (tc(5), tc(8), tc(12))


def _state(cfg):
    return snapshot(cfg.paths.state)


def _crash_on_apply(monkeypatch, k, extra=None):
    """_atomic_write: Aufruf 1 = Journal, danach Dateien; Absturz beim Anwenden der Datei k (0-basiert)."""
    real = paper._atomic_write
    calls = []

    def flaky(path, text):
        calls.append(Path(path).name)
        if len(calls) == k + 2:
            raise OSError("Absturz beim Anwenden (Test)")
        real(path, text)
        if extra is not None and len(calls) == 1:
            extra()

    monkeypatch.setattr(paper, "_atomic_write", flaky)
    return real, calls


@pytest.mark.parametrize("scenario,k", [("lock", 0), ("lock", 1), ("limit", 0), ("limit", 1), ("limit", 2)])
def test_crash_while_applying_journal_is_completed_bit_identical(tmp_path, monkeypatch, scenario, k):
    make = _lock_scenario if scenario == "lock" else _limit_scenario
    clean, crash = make_cfg(tmp_path / "clean"), make_cfg(tmp_path / "crash")
    pc, (t_create, t_crash, t_next) = make(clean)
    px, _ = make(crash)
    for c, p in ((clean, pc), (crash, px)):
        tick(c, p, t_create)
    tick(clean, pc, t_crash)
    real, calls = _crash_on_apply(monkeypatch, k)
    res = tick(crash, px, t_crash)
    monkeypatch.setattr(paper, "_atomic_write", real)
    assert res.exit_code == 1 and any("Journal" in e for e in res.errors)
    assert paper.journal_path(crash).exists() and calls[0] == "journal.json"
    if scenario == "lock" and k == 1:  # Ledger angewendet, portfolio.json noch nicht
        assert ledger(crash, "s1")["position"] is None
        assert not (json.loads(paper.portfolio_path(crash).read_text())["day"] or {}).get("locked")
    # naechster Tick wendet das Journal zuerst an -> bitgleich zum sauberen Lauf
    res = tick(crash, px, t_crash)
    assert res.exit_code == 0 and any("Journal" in n for n in res.notes) and not paper.journal_path(crash).exists()
    assert _state(crash) == _state(clean)
    for c, p in ((clean, pc), (crash, px)):
        tick(c, p, t_next)
    assert _state(crash) == _state(clean)
    if scenario == "lock":  # Sperre blieb erhalten: kein Wiedereinstieg am selben UTC-Tag
        led = ledger(crash, "s1")
        assert led["position"] is None and len(led["trades"]) == 1
        assert json.loads(paper.portfolio_path(crash).read_text())["day"]["locked"] is True
    else:
        assert any(e["type"] == "limit" for e in ledger(crash, "B|sigvol|k=1")["events"])
    check_invariants(crash)


def test_kill_between_journal_and_apply_still_applies_everything(tmp_path, monkeypatch):
    clean, other = make_cfg(tmp_path / "clean"), make_cfg(tmp_path / "other")
    pc, (t_create, t_crash, _) = _limit_scenario(clean)
    po, _ = _limit_scenario(other)
    for c, p in ((clean, pc), (other, po)):
        tick(c, p, t_create)
        tick(c, p, t_crash)
    # gleicher Lauf, aber KILL entsteht direkt nach dem Journal
    third = make_cfg(tmp_path / "third")
    p3, _ = _limit_scenario(third)
    tick(third, p3, t_create)
    kill = third.paths.state / "KILL"
    real, calls = _crash_on_apply(monkeypatch, 99, extra=lambda: kill.write_text("x", encoding="utf-8"))
    res = tick(third, p3, t_crash)
    monkeypatch.setattr(paper, "_atomic_write", real)
    assert not res.kill and res.exit_code == 0 and not paper.journal_path(third).exists()
    state = _state(third)
    state.pop("KILL")
    assert state == _state(clean) == _state(other)
    res = tick(third, p3, t_crash + timedelta(hours=8))
    assert res.kill and res.processed_bars == 0


def test_journal_patches_current_desk_instead_of_overwriting(cfg, monkeypatch):
    wf = {"mean": 0.01, "std": 0.001, "max_drawdown": 0.0001}
    write_desk(cfg, [entry("s1", "BTC", wf=wf)])
    prov = Provider({"BTC": make_bars([100.0] * 12, [0] * 6 + [1] * 6)})
    tick(cfg, prov, tc(5))
    real, _ = _crash_on_apply(monkeypatch, 0)  # Absturz vor der ersten Datei: Journal bleibt liegen
    res = tick(cfg, prov, tc(8))
    monkeypatch.setattr(paper, "_atomic_write", real)
    assert res.exit_code == 1 and res.stopped == ["s1"]
    jtext = paper.journal_path(cfg).read_text(encoding="utf-8")
    journal = json.loads(jtext)
    assert "desk.json" not in journal["files"] and [x["id"] for x in journal["desk_patch"]] == ["s1"]
    # dazwischen laeuft "nightly" und fuegt eine Strategie hinzu
    desk = nightly.load_desk(cfg)
    desk["strategies"]["NEW"] = entry("NEW", "ETH", stage="lab")
    nightly.save_desk(cfg, desk)
    st = paper.load_state(cfg)
    assert not paper.journal_path(cfg).exists() and st["ledgers"]["s1"]["status"] == "stopped"
    strategies_ = st["desk"]["strategies"]
    assert "NEW" in strategies_ and strategies_["s1"]["paper_stopped"]["reason"]
    assert strategies_["s1"]["stage"] == "paper" and len(strategies_["s1"]["history"]) == 1
    after_once = snapshot(cfg.paths.state)
    # dasselbe Journal noch einmal anwenden: nichts doppelt
    paper.journal_path(cfg).write_text(jtext, encoding="utf-8")
    paper.load_state(cfg)
    assert snapshot(cfg.paths.state) == after_once
    # ID fehlt inzwischen -> uebersprungen mit Hinweis, Rest wird angewendet
    desk = nightly.load_desk(cfg)
    del desk["strategies"]["s1"]
    nightly.save_desk(cfg, desk)
    paper.journal_path(cfg).write_text(jtext, encoding="utf-8")
    st = paper.load_state(cfg)
    assert "s1" not in st["desk"]["strategies"] and "NEW" in st["desk"]["strategies"]
    assert any("s1" in n and "fehlt" in n for n in st["journal_notes"])
    assert not paper.journal_path(cfg).exists()


def test_corrupt_or_unsafe_journal_is_never_applied(cfg):
    write_desk(cfg, [entry("s1", "BTC")])
    prov = Provider({"BTC": make_bars([100.0] * 12, [0] * 6 + [1] * 6)})
    tick(cfg, prov, tc(5))
    jp = paper.journal_path(cfg)
    for bad in ("{kaputt", json.dumps({"schema": 1, "tick_utc": "2026-01-02T00:00:00Z",
                                       "files": {"../evil.json": "{}"}}),
                json.dumps({"schema": 1, "tick_utc": "2026-01-02T00:00:00Z",
                            "files": {"paper/portfolio.json": "{nicht json"}})):
        jp.write_text(bad, encoding="utf-8")
        before = snapshot(cfg.paths.root)
        res = tick(cfg, prov, tc(8))
        assert res.exit_code == 1 and "Journal" in res.errors[0] and snapshot(cfg.paths.root) == before
        with pytest.raises(DataError):
            paper.load_state(cfg)
    # KILL hat Vorrang: ein offenes Journal bleibt dann unangetastet
    jp.write_text(json.dumps({"schema": 1, "tick_utc": "2026-01-02T00:00:00Z", "files": {}}), encoding="utf-8")
    (cfg.paths.state / "KILL").write_text("x", encoding="utf-8")
    assert tick(cfg, prov, tc(8)).kill and jp.exists()
    (cfg.paths.state / "KILL").unlink()
    st = paper.load_state(cfg)
    assert not jp.exists() and set(st["ledgers"]) == {"s1"} and st["portfolio"]["capital"] == cfg.paper.capital


# ---------------------------------------------------------------------------
# Risiko-Regeln
# ---------------------------------------------------------------------------
def test_position_limit_over_all_strategies(cfg):
    cfg.paper.max_open_positions = 2
    write_desk(cfg, [entry("A", "A1"), entry("B", "B1"), entry("C", "C1")])
    base = [100.0] * 12
    prov = Provider({"A1": make_bars(base, [0] * 6 + [1, 1, 1, 0, 0, 0], symbol="A1"),
                     "B1": make_bars(base, [0] * 6 + [1] * 6, symbol="B1"),
                     "C1": make_bars(base, [0] * 6 + [1] * 6, symbol="C1")})
    tick(cfg, prov, tc(5))
    res = tick(cfg, prov, tc(11))
    led_c = ledger(cfg, "C")
    limits = [e for e in led_c["events"] if e["type"] == "limit"]
    assert len(limits) == 1 and limits[0]["close_utc"] == iso(tc(6))  # nur einmal geloggt
    assert "Positionslimit (2) erreicht - kein Einstieg" in limits[0]["text"]
    # A schliesst an Bar 9 (sortiert zuerst) -> C steigt an derselben Bar ein
    assert led_c["position"]["entry_close_utc"] == iso(tc(9))
    assert ledger(cfg, "B")["position"]["entry_close_utc"] == iso(tc(6))
    assert res.open_positions == 2
    assert "Offene Positionen: 2/2" in paper.format_tick(res)
    check_invariants(cfg, res)


def test_daily_loss_lock_until_next_utc_day(cfg):
    cfg.paper.risk_frac_capital = cfg.paper.max_risk_per_trade = cfg.paper.worst_case_move = 0.5
    closes = [100.0] * 7 + [90.0, 91.0, 92.0, 93.0, 94.0, 95.0]
    write_desk(cfg, [entry("s1", "BTC")])
    prov = Provider({"BTC": make_bars(closes, [0] * 6 + [1] * 7)})
    tick(cfg, prov, tc(5))  # Bar 5 schliesst 2026-01-02 00:00 UTC
    res = tick(cfg, prov, tc(9))
    led = ledger(cfg, "s1")
    assert res.locked and led["position"] is None and len(led["trades"]) == 1
    tr = led["trades"][0]
    assert tr["exit_close_utc"] == iso(tc(7)) and tr["exit_price"] == 90.0
    assert "Tagesverlust-Sperre" in tr["reason_exit"]
    assert any(e["type"] == "day_lock" for e in led["events"])
    pf = json.loads(paper.portfolio_path(cfg).read_text())
    assert pf["day"]["utc_date"] == "2026-01-02" and pf["day"]["locked"] is True
    assert pf["day"]["start_equity"] == cfg.paper.capital
    # Bars 10 (20:00) noch gesperrt, Bar 11 schliesst 2026-01-03 00:00 -> neuer Tag, Einstieg
    res = tick(cfg, prov, tc(11))
    led = ledger(cfg, "s1")
    assert led["position"]["entry_close_utc"] == iso(tc(11)) and not res.locked
    pf = json.loads(paper.portfolio_path(cfg).read_text())
    assert pf["day"]["utc_date"] == "2026-01-03" and pf["day"]["locked"] is False
    check_invariants(cfg, res)


def test_kill_before_and_during_tick_writes_nothing(cfg):
    write_desk(cfg, [entry("s1", "BTC")])
    bars = make_bars([100.0] * 12, [0] * 6 + [1] * 6)
    prov = Provider({"BTC": bars})
    tick(cfg, prov, tc(5))
    kill = cfg.paths.state / "KILL"
    kill.write_text("stop", encoding="utf-8")
    before, alarms = snapshot(cfg.paths.root), []
    prov.calls.clear()
    res = tick(cfg, prov, tc(11), alarms)
    assert res.kill and res.exit_code == 0 and prov.calls == [] and snapshot(cfg.paths.root) == before
    assert any("KILL aktiv (state/KILL) - paper-tick gestoppt, nichts gebucht" in a for a in alarms)
    assert "naechste" in paper.format_tick(res)
    kill.unlink()

    def provider_sets_kill(st, c):
        kill.write_text("mitten im Tick", encoding="utf-8")
        return bars

    before = snapshot(cfg.paths.root)
    res = paper.run_tick(cfg, bars_provider=provider_sets_kill, now=tc(11), alarm=lambda _t: None)
    assert res.kill and res.exit_code == 0 and res.changed_files == []
    after = snapshot(cfg.paths.root)
    after.pop("state/KILL")
    assert after == before
    kill.unlink()
    res = tick(cfg, prov, tc(11))  # danach werden die verpassten Bars nachgeholt
    assert res.processed_bars == 6 and ledger(cfg, "s1")["position"] is not None


# ---------------------------------------------------------------------------
# Re-Optimierung
# ---------------------------------------------------------------------------
def _daily_bars(n, seed=7, tweak_after=None):
    df = make_synthetic("1d", n, seed, edge=0.5, start="2024-01-01")
    if tweak_after is not None:
        rng = np.random.default_rng(99)
        f = np.ones(n)
        f[tweak_after + 1:] = np.exp(rng.normal(0, 0.05, n - tweak_after - 1))
        df = df.copy()
        for col in ("open", "high", "low", "close"):
            df[col] = df[col].to_numpy() * f
    return Bars(df, "BTC", "1d", "synthetic")


def _reopt_setup(root, bars):
    c = make_cfg(root)
    c.paper.reopt_min_days, c.paper.reopt_days = 30, 30
    write_desk(c, [entry("t1", "BTC", template="tsmom", params={"n": 5}, tf="1d", axes={"n": [5, 10, 20]})])
    t = pd.DatetimeIndex(bars.df.index)
    return c, Provider({"BTC": bars}), [ts.to_pydatetime() + timedelta(days=1) for ts in t]


def test_reopt_every_30_days_causal_with_real_sweep(tmp_path):
    ca, pa, close_a = _reopt_setup(tmp_path / "a", _daily_bars(125))
    cb, pb, _ = _reopt_setup(tmp_path / "b", _daily_bars(125, tweak_after=89))
    for c, p in ((ca, pa), (cb, pb)):
        tick(c, p, close_a[59])
        res = tick(c, p, close_a[124])
        assert res.exit_code == 0
    ha, hb = ledger(ca, "t1")["reopt_history"], ledger(cb, "t1")["reopt_history"]
    assert [h["close_utc"] for h in ha] == [iso(close_a[i]) for i in (59, 89, 119)]
    assert ha[:2] == hb[:2]  # Bars nach t veraendert -> gleiche Re-Optimierung an t (kausal)
    assert all(set(h) == {"close_utc", "old", "new", "plateau_ok", "reasons"} for h in ha)
    assert all(h["new"]["n"] in (5, 10, 20) for h in ha)
    assert len([e for e in ledger(ca, "t1")["events"] if e["type"] == "reopt"]) == 3


def test_reopt_switches_params_and_positions(tmp_path, monkeypatch):
    bars = _daily_bars(125)
    c, prov, close = _reopt_setup(tmp_path, bars)
    c.paper.reopt_lookback_days = 40
    seen = []

    def fake_sweep(window, tpl, engine_cfg, sweep_cfg, *a, **k):
        seen.append((len(window), window.times[-1], window.times[0], tpl.axes))
        return SimpleNamespace(chosen_params={"n": 5 if len(seen) == 1 else 10}, plateau_ok=len(seen) == 1,
                               reasons=[] if len(seen) == 1 else ["einzelne glueckliche Spitze"])

    monkeypatch.setattr(sweep_mod, "sweep", fake_sweep)
    tick(c, prov, close[59])
    tick(c, prov, close[100])
    led = ledger(c, "t1")
    t = pd.DatetimeIndex(bars.df.index)
    assert [s[1] for s in seen] == [t[59], t[89]]                # nur Bars bis einschliesslich t
    assert all(s[0] == 40 for s in seen) and seen[1][2] == t[50]  # Lookback 40 Tage
    assert seen[0][3] == {"n": (5, 10, 20)}                       # Teil-Gitter aus idea.axes
    assert led["params"] == {"n": 10} and led["params_since_close_utc"] == iso(close[89])
    assert led["reopt_history"][1]["old"] == {"n": 5} and led["reopt_history"][1]["plateau_ok"] is False
    # Positionen ab Bar 89 mit den neuen Parametern: Einheits-Returns == Engine mit stueckweisen Positionen
    p5 = strategies.get("tsmom").position_fn(bars, {"n": 5})
    p10 = strategies.get("tsmom").position_fn(bars, {"n": 10})
    pos = np.where(np.arange(len(bars)) >= 89, p10, p5)[60:101]
    exp_r = engine.unit_returns(bars.close[60:101], pos, c.engine, "1d")[:-1]
    assert np.allclose([u["r"] for u in led["unit_returns"]], exp_r, rtol=0, atol=1e-15)
    check_invariants(c)


# ---------------------------------------------------------------------------
# Drift-Kill, Auswahl, Fehler
# ---------------------------------------------------------------------------
def test_drift_kill_stops_strategy_and_marks_desk(cfg):
    wf = {"mean": 0.01, "std": 0.001, "max_drawdown": 0.0001}
    write_desk(cfg, [entry("s1", "BTC", wf=wf), entry("s2", "ETH")])
    prov = Provider({"BTC": make_bars([100.0] * 12, [0] * 6 + [1] * 6),
                     "ETH": make_bars([100.0] * 12, [0] * 6 + [1] * 6, symbol="ETH")})
    tick(cfg, prov, tc(5))
    alarms = []
    res = tick(cfg, prov, tc(8), alarms)
    assert res.stopped == ["s1"] and res.exit_code == 0
    led = ledger(cfg, "s1")
    assert led["status"] == "stopped" and led["position"] is None
    assert led["trades"][-1]["reason_exit"].startswith("Drift-Kill:")
    assert led["stop"]["reason"] and led["stop"]["dd"] > 0 and led["events"][-1]["type"] == "drift_kill"
    # je Bar geprueft: Kill an Bar 7 (erster Einheits-Return), Bar 8 wird nicht mehr gebucht
    assert led["stop"]["utc"] == iso(tc(7)) == led["last_close_utc"] == led["trades"][-1]["exit_close_utc"]
    assert any("!!! DRIFT-KILL s1" in a for a in alarms)
    st = nightly.load_desk(cfg)["strategies"]["s1"]
    assert st["stage"] == "paper" and set(st["paper_stopped"]) == {"utc", "reason"}
    assert st["history"][-1]["from"] == st["history"][-1]["to"] == "paper"
    assert st["history"][-1]["reason"].startswith("drift-kill: ")
    assert ledger(cfg, "s2")["status"] == "active"  # ohne WF-Kennzahlen kein Kill
    check_invariants(cfg, res)
    before = paper.ledger_path(cfg, "s1").read_bytes()
    prov.calls.clear()
    res = tick(cfg, prov, tc(11))
    assert prov.calls == ["s2"] and paper.ledger_path(cfg, "s1").read_bytes() == before
    assert "GESTOPPT" in paper.format_tick(res)


def test_drift_kill_per_bar_hourly_ticks_equal_one_catch_up_tick(tmp_path):
    """Reviewer-Szenario: long, 25 Bars -1 %, dann +2 %; WF mean 0, std 0.01 -> Kill bei n = 20."""
    wf = {"mean": 0.0, "std": 0.01}
    closes = [100.0] * 6 + [100.0 * 0.99 ** k for k in range(1, 26)]
    closes += [closes[-1] * 1.02 ** k for k in range(1, 16)]
    n = len(closes)
    runs = {}
    for name in ("hourly", "catchup"):
        c = make_cfg(tmp_path / name)
        write_desk(c, [entry("s1", "BTC", tf="1h", wf=wf)])
        prov = Provider({"BTC": make_bars(closes, [0] * 6 + [1] * (n - 6), tf="1h")})
        tick(c, prov, tc(5, 1))
        alarms, stopped_at = [], []
        for i in (range(6, n) if name == "hourly" else [n - 1]):
            if tick(c, prov, tc(i, 1), alarms).stopped:
                stopped_at.append(i)
        runs[name] = (c, alarms, stopped_at)
    ch, cc = runs["hourly"][0], runs["catchup"][0]
    assert paper.ledger_path(ch, "s1").read_bytes() == paper.ledger_path(cc, "s1").read_bytes()
    led = ledger(ch, "s1")
    assert led["status"] == "stopped" and led["position"] is None and len(led["unit_returns"]) == 20
    assert led["stop"]["utc"] == led["last_close_utc"] == led["trades"][-1]["exit_close_utc"] == iso(tc(26, 1))
    assert led["stop"]["z"] < -3.0 and led["realized_pnl"] == ledger(cc, "s1")["realized_pnl"] < 0
    assert runs["hourly"][2] == [26] and runs["catchup"][2] == [n - 1]
    assert all(len(r[1]) == 1 and "!!! DRIFT-KILL s1" in r[1][0] for r in runs.values())
    pf_h, pf_c = (json.loads(paper.portfolio_path(c).read_text()) for c in (ch, cc))
    assert pf_h["day"] == pf_c["day"]

    def no_tick_times(e):
        e = dict(e, paper_stopped={k: v for k, v in e["paper_stopped"].items() if k != "utc"})
        e["history"] = [{k: v for k, v in h.items() if k != "utc"} for h in e["history"]]
        return e

    eh, ec = (nightly.load_desk(c)["strategies"]["s1"] for c in (ch, cc))
    assert no_tick_times(eh) == no_tick_times(ec) and eh["stage"] == "paper"


def test_inactive_stages_ignored_and_retired_position_is_closed(cfg):
    write_desk(cfg, [entry("act", "BTC"), entry("lab1", "LAB", stage="lab"), entry("ret1", "RET", stage="retired")])
    prov = Provider({"BTC": make_bars([100.0] * 12, [0] * 6 + [1] * 6)})
    tick(cfg, prov, tc(5))
    tick(cfg, prov, tc(7))
    assert set(prov.calls) == {"act"}
    assert not paper.ledger_path(cfg, "lab1").exists() and not paper.ledger_path(cfg, "ret1").exists()
    assert ledger(cfg, "act")["position"] is not None
    desk = nightly.load_desk(cfg)
    desk["strategies"]["act"]["stage"] = "retired"  # z. B. spaeter durch recheck
    nightly.save_desk(cfg, desk)
    res = tick(cfg, prov, tc(9))
    led = ledger(cfg, "act")
    assert led["position"] is None and led["trades"][-1]["exit_close_utc"] == iso(tc(8))
    assert "nicht aktiv" in led["trades"][-1]["reason_exit"] and res.open_positions == 0
    prov.calls.clear()
    tick(cfg, prov, tc(11))
    assert prov.calls == []  # flat und nicht aktiv -> nicht mehr geladen


def test_data_error_of_one_strategy_does_not_stop_others(cfg):
    write_desk(cfg, [entry("a", "BTC"), entry("b", "ETH")])
    prov = Provider({"BTC": make_bars([100.0] * 12, [0] * 6 + [1] * 6), "ETH": DataError("Boerse weg (Test)")})
    res = tick(cfg, prov, tc(5))
    res = tick(cfg, prov, tc(8))
    assert res.exit_code == 0 and any("Boerse weg" in e for e in res.errors)
    assert ledger(cfg, "a")["position"] is not None and not paper.ledger_path(cfg, "b").exists()
    assert "FEHLER" in paper.format_tick(res)
    prov.data["BTC"] = DataError("auch weg")
    before = snapshot(cfg.paths.root)
    res = tick(cfg, prov, tc(11))
    assert res.exit_code == 1 and snapshot(cfg.paths.root) == before


def test_corrupt_files_raise_clear_error_and_are_not_overwritten(cfg):
    write_desk(cfg, [entry("s1", "BTC")])
    prov = Provider({"BTC": make_bars([100.0] * 12, [0] * 6 + [1] * 6)})
    tick(cfg, prov, tc(5))
    path = paper.ledger_path(cfg, "s1")
    path.write_text("{kaputt", encoding="utf-8")
    res = tick(cfg, prov, tc(8))
    assert res.exit_code == 1 and "unlesbar" in res.errors[0] and path.read_text() == "{kaputt"
    with pytest.raises(DataError):
        paper.load_ledger(cfg, "s1")
    path.unlink()
    pfp = paper.portfolio_path(cfg)
    pfp.write_text(json.dumps({"schema": 1, "capital": -5}), encoding="utf-8")
    res = tick(cfg, prov, tc(8))
    assert res.exit_code == 1 and "capital" in res.errors[0] and not path.exists()


def _equity(cfg):
    st = paper.load_state(cfg)
    cap = st["portfolio"]["capital"]
    return paper.portfolio_equity(st["ledgers"], None, cap, st["archived"]), st


def test_archived_ledger_keeps_its_money_in_portfolio_equity(cfg):
    from strategy_desk import promote

    closes = [100.0] * 6 + [102.0, 104.0, 106.0, 105.0, 105.0, 105.0, 106.0, 108.0, 107.0]
    sig = [0] * 6 + [1, 1, 0, 0, 0, 0, 1, 1, 1]
    write_desk(cfg, [entry("s1", "BTC")])
    prov = Provider({"BTC": make_bars(closes, sig)})
    tick(cfg, prov, tc(5))
    tick(cfg, prov, tc(9))
    old = ledger(cfg, "s1")
    assert old["position"] is None and old["realized_pnl"] > 0
    desk = nightly.load_desk(cfg)  # recheck stuft nach lab herab, nightly bestaetigt danach neu
    st = desk["strategies"]["s1"]
    st["history"].append({"utc": iso(tc(9)), "from": "paper", "to": "lab", "reason": "recheck (Test)"})
    st.update(stage="lab", stage_since_utc=iso(tc(9)), last_confirmed_utc=iso(tc(9) + timedelta(hours=1)))
    nightly.save_desk(cfg, desk)
    eq_before, _ = _equity(cfg)
    assert eq_before == pytest.approx(cfg.paper.capital + old["realized_pnl"], **APPROX)
    pres = promote.promote(cfg, "s1", now=tc(9) + timedelta(hours=2))
    assert pres.ok and pres.archived and not paper.ledger_path(cfg, "s1").exists()
    eq_after, state = _equity(cfg)
    assert eq_after == eq_before and len(state["archived"]) == 1  # bitgenau gleich
    assert state["archived"][0]["realized_pnl"] == old["realized_pnl"]
    res = tick(cfg, prov, tc(11))  # frischer Ledger, kein Rueckwaertshandel
    assert res.equity == eq_before and ledger(cfg, "s1")["trades"] == []
    res = tick(cfg, prov, tc(14))
    fresh = ledger(cfg, "s1")
    assert fresh["position"] is not None
    new_pnl = fresh["realized_pnl"] + paper.unrealized_pnl(fresh)
    assert res.equity == pytest.approx(eq_before + new_pnl, **APPROX) and _equity(cfg)[0] == res.equity
    # Groesse des neuen Einstiegs aus der Equity INKLUSIVE archiviertem Gewinn
    assert fresh["position"]["notional"] == pytest.approx(0.10 * eq_before, **APPROX)
    # Archiv mit offener Position -> klarer Fehler, nichts geraten
    arch = paper.archive_dir(cfg) / "kaputt.20260101T000000Z.json"
    arch.write_text(json.dumps(dict(old, position=fresh["position"])), encoding="utf-8")
    with pytest.raises(DataError):
        paper.load_state(cfg)
    assert tick(cfg, prov, tc(14)).exit_code == 1


def test_no_desk_is_clean_noop(cfg):
    res = tick(cfg, Provider({}), tc(5))
    assert res.exit_code == 0 and res.changed_files == [] and not paper.paper_dir(cfg).exists()
    out = paper.format_tick(res)
    assert "keine aktiven Strategien" in out and out.isascii()


def test_ledger_filename_safe_and_collision_free(cfg):
    names = {paper.ledger_filename(s) for s in ("a|b", "a_b", "a/b", "BTC|tsmom|n=5", "..", "portfolio")}
    assert len(names) == 6 and "portfolio.json" not in names
    assert all(set(n) <= set("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789._-") for n in names)
    assert not any(n.startswith(".") for n in names)
    assert paper.ledger_path(cfg, "a|b").parent == cfg.paths.state / "paper"


def test_format_tick_ascii_summary(cfg):
    write_desk(cfg, [entry("s1", "BTC")])
    prov = Provider({"BTC": make_bars([100.0] * 12, [0] * 6 + [1] * 6)})
    tick(cfg, prov, tc(5))
    out = paper.format_tick(tick(cfg, prov, tc(8)))
    assert out.isascii()
    for part in ("s1 [paper]", "Position long", "Portfolio-Equity", "Tagesverlust", "Offene Positionen: 1/5"):
        assert part in out


def test_paper_never_imports_live():
    tree = ast.parse((ROOT / "strategy_desk" / "paper.py").read_text(encoding="utf-8"))
    mods = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            mods.add(node.module or "")
            mods.update(a.name for a in node.names)
        elif isinstance(node, ast.Import):
            mods.update(a.name for a in node.names)
    assert not any(m == "live" or m.endswith(".live") for m in mods)
    code = "import sys, strategy_desk.paper; sys.exit(1 if 'strategy_desk.live' in sys.modules else 0)"
    assert subprocess.run([sys.executable, "-c", code], cwd=str(ROOT)).returncode == 0


def test_default_provider_uses_entry_source_on_cfg_copy(cfg):
    cfg.data.synthetic_bars = 200
    write_desk(cfg, [entry("syn", "BTC", template="tsmom", params={"n": 20})])  # source synthetic, tf 4h
    assert cfg.data.source == "binance_perp"
    res = paper.run_tick(cfg, now=datetime(2026, 2, 1, tzinfo=timezone.utc), alarm=lambda _t: None)
    assert res.exit_code == 0 and res.errors == []
    led = ledger(cfg, "syn")
    assert led["last_close_utc"] == "2026-01-01T00:00:00Z" and led["source"] == "synthetic"
    assert cfg.data.source == "binance_perp" and cfg.data.cache_hours == 12.0  # Original unveraendert


def test_default_provider_uses_synthetic_params_from_desk(monkeypatch):
    """Synthetische Strategien: paper-tick/recheck laden dieselben Daten wie der Nachtlauf."""
    from strategy_desk import data as D, paper as P
    from strategy_desk.config import Config
    seen = {}

    def fake_load(sym, cfg, now_ms=None):
        seen.update(edge=cfg.data.synthetic_edge, seed=cfg.data.synthetic_seed, bars=cfg.data.synthetic_bars,
                    source=cfg.data.source)
        return "bars"

    monkeypatch.setattr(D, "load_bars", fake_load)
    st = {"symbol": "BTC", "source": "synthetic", "tf": "4h", "synthetic": {"edge": 0.5, "seed": 7, "bars": 3000}}
    assert P._default_provider(0)(st, Config()) == "bars"
    assert seen == {"edge": 0.5, "seed": 7, "bars": 3000, "source": "synthetic"}
