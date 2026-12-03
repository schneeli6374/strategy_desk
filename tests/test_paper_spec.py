"""Black-Box-Tests Phase 7a (Paper-Engine, Risikoschicht, Drift-Kill) - nur aus SPEC §9 + Vertrag.

Geschrieben ohne Kenntnis von paper.py/risk.py/live.py/drift.py. Daten kommen ausschliesslich
ueber den injizierbaren bars_provider (handgebaute, wachsende Bars), desk.json wird im
tmp-Root selbst gebaut (cfg.paths.root = tmp_path). Kein Netz.
"""
from __future__ import annotations

import dataclasses
import inspect
import json
import math
import re
import subprocess
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from strategy_desk import config as config_mod
from strategy_desk import engine, nightly, strategies
from strategy_desk import sweep as sweep_mod
from strategy_desk.config import Config, PaperConfig
from strategy_desk.data import Bars, make_synthetic
from strategy_desk.net import DataError

ROOT = Path(__file__).resolve().parent.parent
UTC = timezone.utc
START = datetime(2025, 12, 31, 12, 0, tzinfo=UTC)
COST = 0.0005      # fee 4 bp + slippage 1 bp je Seite
FUND_4H = 0.0001   # 2 bp je 8 h -> 1 bp je 4h-Bar
LENIENT_WF = {"mean": 0.0, "std": 1.0, "max_drawdown": 0.9, "n_bars": 1000, "oos_days": 365,
              "pf": 1.2, "sharpe": 1.0, "total_return": 0.1}


def _paper():
    return pytest.importorskip("strategy_desk.paper")


def _risk():
    return pytest.importorskip("strategy_desk.risk")


def _live():
    return pytest.importorskip("strategy_desk.live")


# ---------------------------------------------------------------------------
# Hilfen
# ---------------------------------------------------------------------------
def make_cfg(root) -> Config:
    cfg = Config()
    cfg.paths.root = Path(root)
    cfg.engine.fee_bp = 4.0
    cfg.engine.slippage_bp = 1.0
    cfg.engine.funding_bp_8h = 2.0
    return cfg


def T(s) -> pd.Timestamp:
    """UTC-Zeitstempel aus einem Ledger-String (Format im Vertrag nicht festgelegt)."""
    t = pd.Timestamp(s)
    return t.tz_localize("UTC") if t.tzinfo is None else t.tz_convert("UTC")


class Feed:
    """bars_provider-Fake: liefert je Symbol nur Bars mit T_close <= now (wachsende Serie)."""

    def __init__(self, series, tf="4h", start=START):
        self.series = {k: np.asarray(v, dtype=np.float64) for k, v in series.items()}
        self.tf = tf
        self.start = start
        self.delta = timedelta(hours=config_mod.tf_hours(tf))
        self.now = None
        self.calls = []
        self.fail = set()
        self.on_call = None

    def t_open(self, i):
        return self.start + i * self.delta

    def t_close(self, i):
        return self.start + (i + 1) * self.delta

    def set_k(self, k):
        self.now = self.t_close(k) + timedelta(minutes=30)
        return self.now

    def bars(self, sym, closes=None):
        c = self.series[sym] if closes is None else np.asarray(closes, dtype=np.float64)
        ms = np.array([int(self.t_open(i).timestamp() * 1000) for i in range(len(c))], dtype=np.int64)
        idx = pd.DatetimeIndex(pd.to_datetime(ms, unit="ms", utc=True), name="t")
        df = pd.DataFrame({"open": c.copy(), "high": c.copy(), "low": c.copy(), "close": c.copy(),
                           "volume": np.ones(len(c))}, index=idx)
        return Bars(df, sym, self.tf, "synthetic")

    def __call__(self, st, cfg):
        self.calls.append(st["id"])
        if self.on_call is not None:
            self.on_call(st)
        sym = st["symbol"]
        if sym in self.fail:
            raise DataError("Testfehler: keine Daten fuer %s" % sym)
        c = self.series[sym]
        n = sum(1 for i in range(len(c)) if self.t_close(i) <= self.now)
        return self.bars(sym, c[:n])


def entry(sid, symbol="BTC", stage="paper", params=None, tf="4h", wf=None, axes=None):
    return {
        "id": sid, "symbol": symbol, "template": "tsmom", "params": dict(params or {"n": 5}),
        "tf": tf, "source": "synthetic",
        "idea": {"id": "idee-1", "edge": "Trend", "who_loses": "Gegentrend", "axes": axes or {},
                 "source": "test"},
        "stage": stage, "stage_since_utc": "2025-06-01T00:00:00Z", "history": [],
        "created_utc": "2025-06-01T00:00:00Z", "last_confirmed_utc": "2025-06-01T00:00:00Z",
        "run_id": "run-1", "wf": dict(wf or LENIENT_WF), "gates": {}, "spec_warnings": [],
    }


def write_desk(cfg, *entries):
    nightly.save_desk(cfg, {"schema": 1, "updated_utc": None,
                            "strategies": {e["id"]: e for e in entries}})


def tick(cfg, feed, k, **kw):
    now = feed.set_k(k)
    return _paper().run_tick(cfg, bars_provider=feed, now=now, **kw)


def ledger(cfg, sid):
    path = _paper().ledger_path(cfg, sid)
    return json.loads(Path(path).read_text(encoding="utf-8"))


def ledger_bytes(cfg, sid):
    return Path(_paper().ledger_path(cfg, sid)).read_bytes()


def snapshot(root: Path):
    return {str(p.relative_to(root)): p.read_bytes() for p in sorted(root.rglob("*")) if p.is_file()}


def portfolio(cfg):
    return json.loads((Path(cfg.paths.state) / "paper" / "portfolio.json").read_text(encoding="utf-8"))


def rw(n, seed, vol=0.01):
    rng = np.random.default_rng(seed)
    return 100.0 * np.exp(np.cumsum(rng.normal(0.0, vol, n)))


def tsmom_pos(closes, n=5):
    feed = Feed({"X": closes})
    return strategies.get("tsmom").position_fn(feed.bars("X"), {"n": n})


def r_values(led):
    return np.array([float(d["r"]) for d in led["unit_returns"]], dtype=np.float64)


def same_r(got, exp):
    """Ledger-r gegen eigene Rechnung; erlaubt einen fuehrenden r=0 fuer die Init-Bar (Vertrag offen)."""
    if len(got) == len(exp):
        return np.allclose(got, exp, rtol=1e-12, atol=1e-15)
    if len(got) == len(exp) + 1:
        return got[0] == 0.0 and np.allclose(got[1:], exp, rtol=1e-12, atol=1e-15)
    return False


def own_z(r, mean, std):
    r = np.asarray(r, dtype=np.float64)
    return (float(np.mean(r)) - mean) / (std / math.sqrt(len(r)))


def own_dd(r):
    e = np.exp(np.cumsum(np.asarray(r, dtype=np.float64)))
    peak = np.maximum.accumulate(np.maximum(e, 1.0))
    return float(np.max(np.maximum(0.0, 1.0 - e / peak)))


# ---------------------------------------------------------------------------
# risk.py: Groessenregel, Tagesverlust, Positionslimit, KILL
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("frac,maxrisk,worst,equity,expected", [
    (0.10, 0.01, 0.05, 12000.0, 1200.0),     # min(10 %, 20 %) -> Kapital-Anteil bindet
    (0.10, 0.01, 0.20, 12000.0, 600.0),      # min(10 %, 5 %)  -> Risiko-Regel bindet
    (0.50, 0.02, 0.10, 10000.0, 2000.0),     # min(50 %, 20 %)
    (0.03, 0.02, 0.10, 10000.0, 300.0),      # min(3 %, 20 %)
    (0.10, 0.01, 0.05, 0.0, 0.0),
    (0.10, 0.01, 0.05, -500.0, 0.0),
])
def test_position_notional_min_rule(frac, maxrisk, worst, equity, expected):
    risk = _risk()
    pc = dataclasses.replace(PaperConfig(), risk_frac_capital=frac, max_risk_per_trade=maxrisk,
                             worst_case_move=worst)
    assert risk.position_notional(equity, pc) == pytest.approx(expected, rel=1e-12, abs=1e-12)


def test_day_step_boundary_exactly_3pct_and_utc_day_change():
    risk = _risk()
    pc = PaperConfig()
    t1 = datetime(2026, 3, 1, 8, 0, tzinfo=UTC)
    day, newly = risk.day_step(None, t1, 10000.0, 10000.0, pc)
    assert (day.start_equity, day.locked, newly) == (10000.0, False, False)
    date1 = day.utc_date
    thr = 10000.0 * (1 - pc.max_daily_loss)

    fresh = lambda: risk.DayState(date1, 10000.0)  # noqa: E731
    d, newly = risk.day_step(fresh(), t1 + timedelta(hours=4), 10000.0, thr, pc)
    assert d.locked and newly, "genau -3 %% muss sperren (<=), thr=%r" % thr
    d2, newly2 = risk.day_step(fresh(), t1 + timedelta(hours=4), 10000.0, float(np.nextafter(thr, np.inf)), pc)
    assert not d2.locked and not newly2

    # gesperrt bleibt gesperrt am selben UTC-Tag, auch wenn die Equity sich erholt
    d3, newly3 = risk.day_step(d, t1 + timedelta(hours=15, minutes=59), thr, 10000.0, pc)
    assert d3.locked and not newly3
    # 00:30 in UTC+2 ist noch 22:30 UTC desselben Tages -> weiter gesperrt
    t_tz = datetime(2026, 3, 2, 0, 30, tzinfo=timezone(timedelta(hours=2)))
    d4, _ = risk.day_step(d3, t_tz, 10000.0, 10000.0, pc)
    assert d4.locked and d4.utc_date == date1
    # erster Zeitpunkt des neuen UTC-Tages (00:00) -> frei, start_equity = equity_before
    d5, newly5 = risk.day_step(d4, datetime(2026, 3, 2, 0, 0, tzinfo=UTC), 9500.0, 9490.0, pc)
    assert not d5.locked and not newly5
    assert d5.start_equity == 9500.0 and d5.utc_date != date1


def test_can_open_and_kill_file(tmp_path):
    risk = _risk()
    pc = PaperConfig()
    assert risk.can_open(4, pc) and not risk.can_open(5, pc) and not risk.can_open(6, pc)
    cfg = make_cfg(tmp_path)
    assert Path(risk.kill_path(cfg)) == tmp_path / "state" / "KILL"
    assert not risk.kill_active(cfg)
    (tmp_path / "state").mkdir()
    (tmp_path / "state" / "KILL").write_text("", encoding="utf-8")
    assert risk.kill_active(cfg)


# ---------------------------------------------------------------------------
# live.py
# ---------------------------------------------------------------------------
def test_live_adapter_raises_on_every_method():
    live = _live()
    assert issubclass(live.LiveTradingNotSupported, RuntimeError)
    ad = live.LiveAdapter()
    for name in ("place_order", "cancel_order", "get_positions", "get_balance"):
        meth = getattr(ad, name)
        args = [None for p in inspect.signature(meth).parameters.values()
                if p.default is p.empty and p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD)]
        with pytest.raises(live.LiveTradingNotSupported) as ei:
            meth(*args)
        assert "nur Paper-Trading" in str(ei.value), name
        assert str(ei.value).isascii()


def test_paper_never_imports_live(tmp_path):
    _paper()
    code = ("import sys, datetime\n"
            "from pathlib import Path\n"
            "from strategy_desk.config import Config\n"
            "from strategy_desk import paper\n"
            "cfg = Config(); cfg.paths.root = Path(sys.argv[1])\n"
            "now = datetime.datetime(2026, 1, 5, tzinfo=datetime.timezone.utc)\n"
            "res = paper.run_tick(cfg, bars_provider=lambda s, c: 1 / 0, now=now)\n"
            "print('LIVE' if 'strategy_desk.live' in sys.modules else 'NOLIVE', res.exit_code)\n")
    out = subprocess.run([sys.executable, "-W", "error", "-c", code, str(tmp_path)], cwd=str(ROOT),
                         capture_output=True, text=True, timeout=120)
    assert out.returncode == 0, out.stderr
    assert out.stdout.split()[-2:] == ["NOLIVE", "0"], out.stdout


# ---------------------------------------------------------------------------
# paper-tick: erster Tick, Idempotenz, Neustart
# ---------------------------------------------------------------------------
def test_first_tick_no_backfill_then_trades_from_next_bar(tmp_path):
    cfg = make_cfg(tmp_path)
    closes = 100.0 + np.arange(40)          # steigend: Template ist seit Bar 5 long
    feed = Feed({"BTC": closes})
    write_desk(cfg, entry("s1"))
    tick(cfg, feed, 29)
    led = ledger(cfg, "s1")
    assert led["schema"] == 1 and led["id"] == "s1" and led["status"] == "active"
    assert T(led["last_close_utc"]) == feed.t_close(29)
    assert led["position"] is None and led["trades"] == [] and led["realized_pnl"] == 0
    assert any("uebersprungen" in e["text"] for e in led["events"]), led["events"]  # < 365 Tage
    pf = portfolio(cfg)
    assert pf["schema"] == 1 and pf["capital"] == 10000.0

    tick(cfg, feed, 30)
    led = ledger(cfg, "s1")
    pos = led["position"]
    assert pos is not None and pos["side"] == 1
    assert T(pos["entry_close_utc"]) == feed.t_close(30) and pos["entry_price"] == closes[30]
    assert T(led["started_close_utc"]) == feed.t_close(30)
    assert led["trades"] == []


def test_second_tick_without_new_bars_changes_no_ledger(tmp_path):
    cfg = make_cfg(tmp_path)
    feed = Feed({"BTC": rw(80, 1), "ETH": rw(80, 2)})
    write_desk(cfg, entry("a-btc", "BTC"), entry("b-eth", "ETH"))
    tick(cfg, feed, 19)
    tick(cfg, feed, 45)
    before = {sid: ledger_bytes(cfg, sid) for sid in ("a-btc", "b-eth")}
    desk_before = nightly.desk_path(cfg).read_bytes()
    assert ledger(cfg, "a-btc")["trades"] or ledger(cfg, "b-eth")["trades"], "Szenario ohne Trades"
    res = tick(cfg, feed, 45)                       # gleiche Zeit
    assert res.processed_bars == 0
    feed.now = feed.now + timedelta(hours=3)        # spaeter, aber keine neue geschlossene Bar
    res2 = _paper().run_tick(cfg, bars_provider=feed, now=feed.now)
    assert res2.processed_bars == 0 and res2.exit_code == 0
    assert {sid: ledger_bytes(cfg, sid) for sid in before} == before
    assert nightly.desk_path(cfg).read_bytes() == desk_before


def _run_ticks(root, ks, series):
    cfg = make_cfg(root)
    feed = Feed(series)
    write_desk(cfg, entry("a-btc", "BTC"), entry("b-eth", "ETH"))
    for k in ks:
        tick(cfg, feed, k)
    return cfg


def test_one_tick_over_n_bars_equals_two_half_ticks(tmp_path):
    series = {"BTC": rw(90, 3), "ETH": rw(90, 4, 0.015)}
    a = _run_ticks(tmp_path / "a", [19, 79], series)
    b = _run_ticks(tmp_path / "b", [19, 49, 79], series)
    for sid in ("a-btc", "b-eth"):
        la, lb = ledger(a, sid), ledger(b, sid)
        assert la["trades"], "Szenario ohne Trades"
        assert la == lb, sid
    pa, pb = portfolio(a), portfolio(b)
    pa.pop("last_tick_utc", None)
    pb.pop("last_tick_utc", None)
    assert pa == pb


def _restart_step(root, k):
    """Ein Tick des Neustart-Szenarios (auch im frischen Python-Prozess aufrufbar)."""
    cfg = make_cfg(root)
    feed = Feed({"BTC": rw(70, 11), "ETH": rw(70, 12)})
    if not nightly.desk_path(cfg).exists():
        write_desk(cfg, entry("a-btc", "BTC"), entry("b-eth", "ETH"))
    return tick(cfg, feed, k)


def test_ledger_survives_restart(tmp_path):
    ra, rb = tmp_path / "a", tmp_path / "b"
    for k in (19, 39, 59):
        _restart_step(ra, k)
    _restart_step(rb, 19)
    _restart_step(rb, 39)
    cfg_b = make_cfg(rb)
    assert ledger(cfg_b, "a-btc")["position"] is not None or ledger(cfg_b, "b-eth")["position"] is not None
    code = "import sys\nfrom tests.test_paper_spec import _restart_step\n_restart_step(sys.argv[1], 59)\n"
    out = subprocess.run([sys.executable, "-W", "error", "-c", code, str(rb)], cwd=str(ROOT),
                         capture_output=True, text=True, timeout=180)
    assert out.returncode == 0, out.stderr[-2000:]
    cfg_a = make_cfg(ra)
    for sid in ("a-btc", "b-eth"):
        assert ledger(cfg_a, sid) == ledger(cfg_b, sid), sid
        assert _paper().load_ledger(cfg_b, sid) == ledger(cfg_b, sid)


# ---------------------------------------------------------------------------
# Fills, Kosten, Funding, Groesse
# ---------------------------------------------------------------------------
HAND = [100.0] * 10 + [101.0, 102.0, 103.0, 104.0, 105.0, 99.0, 98.0]
# tsmom n=5: Bars 0-9 flat (0), Bars 10-14 long (+1), Bar 15/16 short (-1)


def test_fills_fees_funding_hand_calculation(tmp_path):
    cfg = make_cfg(tmp_path)
    assert cfg.engine.cost_per_side == pytest.approx(COST) and cfg.engine.funding_per_bar("4h") == pytest.approx(FUND_4H)
    assert list(tsmom_pos(HAND)[9:]) == [0, 1, 1, 1, 1, 1, -1, -1]
    feed = Feed({"BTC": HAND})
    write_desk(cfg, entry("s1"))
    tick(cfg, feed, 9)
    res = tick(cfg, feed, 15)

    q1 = 1000.0 / 101.0
    fee_in1 = COST * 1000.0
    f1 = q1 * FUND_4H * (101.0 + 102.0 + 103.0 + 104.0 + 105.0)
    p1 = q1 * (99.0 - 101.0)
    fee_out1 = COST * q1 * 99.0
    realized_close = -fee_in1 - f1 + p1 - fee_out1
    notional2 = 0.10 * (10000.0 + realized_close)
    q2 = -notional2 / 99.0
    fee_in2 = COST * notional2
    realized = realized_close - fee_in2

    led = ledger(cfg, "s1")
    ap = lambda x: pytest.approx(x, rel=1e-9, abs=1e-9)  # noqa: E731
    assert led["realized_pnl"] == ap(realized)
    assert led["fees_paid"] == ap(fee_in1 + fee_out1 + fee_in2)
    assert led["funding_paid"] == ap(f1)
    assert len(led["trades"]) == 1
    tr = led["trades"][0]
    assert (tr["side"], tr["entry_price"], tr["exit_price"]) == (1, 101.0, 99.0)
    assert T(tr["entry_close_utc"]) == feed.t_close(10) and T(tr["exit_close_utc"]) == feed.t_close(15)
    assert tr["qty"] == ap(q1) and tr["fees"] == ap(fee_in1 + fee_out1) and tr["funding"] == ap(f1)
    # pnl: Vertrag legt brutto/netto nicht fest -> beides zulassen
    assert tr["pnl"] in (ap(p1), ap(p1 - fee_in1 - fee_out1 - f1)), tr["pnl"]
    assert tr["reason_entry"].isascii() and tr["reason_exit"].isascii()
    pos = led["position"]
    assert pos["side"] == -1 and pos["qty"] == ap(q2) and pos["entry_price"] == 99.0
    assert pos["notional"] == ap(notional2) and pos["fees"] == ap(fee_in2) and pos["funding"] == ap(0.0)
    assert T(pos["entry_close_utc"]) == feed.t_close(15)
    assert res.equity == ap(10000.0 + realized)
    assert (res.processed_bars, res.trades_opened, res.trades_closed) == (6, 2, 1)

    res = tick(cfg, feed, 16)                     # Short erhaelt Funding, unrealisiert +|q2|*1
    led = ledger(cfg, "s1")
    fund_short = -1 * abs(q2) * 99.0 * FUND_4H
    assert led["position"]["funding"] == ap(fund_short)
    assert led["realized_pnl"] == ap(realized - fund_short)
    assert res.equity == ap(10000.0 + realized - fund_short + abs(q2) * 1.0)


@pytest.mark.parametrize("frac,maxrisk,worst,notional", [
    (0.50, 0.02, 0.10, 2000.0),   # Risiko-Regel bindet: 2 % / 10 % = 20 %
    (0.05, 0.02, 0.10, 500.0),    # Kapital-Anteil bindet
])
def test_entry_size_uses_min_rule(tmp_path, frac, maxrisk, worst, notional):
    cfg = make_cfg(tmp_path)
    cfg.paper.risk_frac_capital, cfg.paper.max_risk_per_trade, cfg.paper.worst_case_move = frac, maxrisk, worst
    feed = Feed({"BTC": HAND})
    write_desk(cfg, entry("s1"))
    tick(cfg, feed, 9)
    tick(cfg, feed, 10)
    pos = ledger(cfg, "s1")["position"]
    assert pos["notional"] == pytest.approx(notional, rel=1e-12)
    assert pos["qty"] == pytest.approx(notional / 101.0, rel=1e-12)
    assert ledger(cfg, "s1")["fees_paid"] == pytest.approx(COST * notional, rel=1e-12)


# ---------------------------------------------------------------------------
# Risiko-Regeln im Tick
# ---------------------------------------------------------------------------
def test_position_limit_sixth_strategy_stays_flat(tmp_path):
    cfg = make_cfg(tmp_path)
    feed = Feed({"BTC": 100.0 + np.arange(20)})
    ids = ["s1", "s2", "s3", "s4", "s5", "s6"]
    write_desk(cfg, *[entry(sid) for sid in reversed(ids)])
    tick(cfg, feed, 9)
    tick(cfg, feed, 10)
    eq = 10000.0
    for sid in ids[:5]:
        pos = ledger(cfg, sid)["position"]
        assert pos is not None and pos["side"] == 1, sid
        # Groesse aus der AKTUELLEN Portfolio-Equity (nach den Eroeffnungskosten davor)
        assert pos["notional"] == pytest.approx(0.10 * eq, rel=1e-12), sid
        eq -= COST * pos["notional"]
    l6 = ledger(cfg, "s6")
    assert l6["position"] is None and l6["trades"] == []
    assert any("Positionslimit" in e["text"] for e in l6["events"]), l6["events"]
    tick(cfg, feed, 11)                              # weiter voll -> s6 bleibt flat
    assert ledger(cfg, "s6")["position"] is None


def test_daily_loss_lock_until_utc_day_change(tmp_path):
    cfg = make_cfg(tmp_path)
    cfg.paper.risk_frac_capital, cfg.paper.max_risk_per_trade, cfg.paper.worst_case_move = 1.0, 0.05, 0.05
    closes = [100.0 + i for i in range(10)] + [110.0, 104.5, 120.0, 121.0, 122.0, 123.0]
    feed = Feed({"BTC": closes})
    assert feed.t_close(10) == datetime(2026, 1, 2, 8, tzinfo=UTC)
    assert feed.t_close(14) == datetime(2026, 1, 3, 0, tzinfo=UTC)
    assert list(tsmom_pos(closes)[10:15]) == [1, -1, 1, 1, 1]
    write_desk(cfg, entry("s1"))
    tick(cfg, feed, 9)
    res = tick(cfg, feed, 13)          # Einstieg Bar 10 (volle Equity), Bar 11 -5 % -> Sperre
    led = ledger(cfg, "s1")
    assert res.locked is True
    assert portfolio(cfg)["day"]["locked"] is True
    assert led["position"] is None, "Bars 12/13 am selben UTC-Tag muessen flat bleiben"
    assert len(led["trades"]) == 1
    tr = led["trades"][0]
    assert T(tr["exit_close_utc"]) == feed.t_close(11) and tr["exit_price"] == 104.5
    assert any("agesverlust" in e["text"] for e in led["events"]), led["events"]

    res = tick(cfg, feed, 14)          # 00:00 UTC neuer Tag -> Sperre aufgehoben, Einstieg
    led = ledger(cfg, "s1")
    assert portfolio(cfg)["day"]["locked"] is False and res.locked is False
    assert led["position"] is not None and T(led["position"]["entry_close_utc"]) == feed.t_close(14)


# ---------------------------------------------------------------------------
# KILL-Schalter
# ---------------------------------------------------------------------------
def test_kill_file_stops_tick_nothing_changes(tmp_path, capfd):
    cfg = make_cfg(tmp_path)
    feed = Feed({"BTC": rw(60, 5)})
    write_desk(cfg, entry("s1"))
    tick(cfg, feed, 19)
    tick(cfg, feed, 30)
    (tmp_path / "state" / "KILL").write_text("stop\n", encoding="utf-8")
    snap = snapshot(tmp_path)
    feed.calls.clear()
    capfd.readouterr()
    res = tick(cfg, feed, 45)
    out = capfd.readouterr()
    assert res.kill is True and res.exit_code == 0
    assert snapshot(tmp_path) == snap
    assert feed.calls == [], "bei KILL darf nichts geladen werden"
    assert "KILL" in (out.out + out.err + _paper().format_tick(res))
    # nach Entfernen holt der naechste Tick die verpassten Bars nach
    (tmp_path / "state" / "KILL").unlink()
    res = tick(cfg, feed, 45)
    assert res.kill is False and res.processed_bars == 15
    assert T(ledger(cfg, "s1")["last_close_utc"]) == feed.t_close(45)


def test_kill_before_first_tick_creates_nothing(tmp_path):
    cfg = make_cfg(tmp_path)
    write_desk(cfg, entry("s1"))
    (tmp_path / "state" / "KILL").write_text("", encoding="utf-8")
    snap = snapshot(tmp_path)
    res = tick(cfg, Feed({"BTC": rw(30, 6)}), 19)
    assert res.exit_code == 0 and res.kill is True
    assert snapshot(tmp_path) == snap and not (tmp_path / "state" / "paper").exists()


def test_kill_created_during_tick_writes_nothing(tmp_path):
    cfg = make_cfg(tmp_path)
    feed = Feed({"BTC": rw(60, 7), "ETH": rw(60, 8)})
    write_desk(cfg, entry("a-btc", "BTC"), entry("b-eth", "ETH"))
    tick(cfg, feed, 19)
    snap = snapshot(tmp_path)
    kill = tmp_path / "state" / "KILL"
    feed.on_call = lambda st: kill.write_text("", encoding="utf-8")
    res = tick(cfg, feed, 40)
    assert res.exit_code == 0 and res.kill is True
    after = snapshot(tmp_path)
    after.pop(str(kill.relative_to(tmp_path)))
    assert after == snap


# ---------------------------------------------------------------------------
# Drift-Kill
# ---------------------------------------------------------------------------
def _drift_setup(tmp_path, wf, k_end, stage="paper"):
    cfg = make_cfg(tmp_path)
    closes = rw(60, 21)
    feed = Feed({"BTC": closes})
    write_desk(cfg, entry("d1", stage=stage, wf=wf))
    tick(cfg, feed, 19)
    res = tick(cfg, feed, k_end)
    pos = tsmom_pos(closes)
    r_exp = engine.unit_returns(closes[20:k_end + 1], pos[20:k_end + 1], cfg.engine, "4h")[:-1]
    return cfg, feed, res, r_exp


def _wf_for_z(target_z):
    closes = rw(60, 21)
    pos = tsmom_pos(closes)
    cfg = make_cfg(Path("."))
    r = engine.unit_returns(closes[20:50], pos[20:50], cfg.engine, "4h")[:-1]
    std = float(np.std(r))
    mean = float(np.mean(r)) - target_z * std / math.sqrt(len(r))
    for rr in (r, np.concatenate([[0.0], r])):           # beide n-Konventionen pruefen
        z = own_z(rr, mean, std)
        assert (z < -3.5) if target_z < 0 else (z > 3.5), z
    return dict(LENIENT_WF, mean=mean, std=std, max_drawdown=10.0)


def _first_kill(r_exp, wf, k_first, pc, lead_zero):
    """Eigene Rechnung (Vertragsaenderung M2): erste Bar, an der drift.check greift.

    Nach Bar k_first + j liegen die Returns r_exp[:j] vor (r[t] wird bei t+1 angehaengt),
    optional mit fuehrendem r=0 der Init-Bar (Vertrag offen). -> (bar, z, dd) oder None.
    """
    for j in range(1, len(r_exp) + 1):
        rr = np.concatenate([[0.0], r_exp[:j]]) if lead_zero else np.asarray(r_exp[:j])
        z = own_z(rr, wf["mean"], wf["std"])
        dd = own_dd(rr)
        if (len(rr) >= pc.drift_min_bars and z < pc.drift_z_kill) or dd > pc.drift_dd_factor * wf["max_drawdown"]:
            return k_first + j, z, dd
    return None


def test_drift_kill_z_below_minus_3(tmp_path, capfd):
    wf = _wf_for_z(-6.0)
    cfg, feed, res, r_exp = _drift_setup(tmp_path, wf, 49, stage="match")
    led = ledger(cfg, "d1")
    assert led["status"] == "stopped" and "d1" in res.stopped
    cands = [c for c in (_first_kill(r_exp, wf, 20, cfg.paper, lz) for lz in (False, True)) if c]
    assert cands
    stop = led["stop"]
    assert any(T(stop["utc"]) == feed.t_close(b) and stop["z"] == pytest.approx(z, rel=1e-9)
               for b, z, _ in cands), (stop, [(feed.t_close(b), z) for b, z, _ in cands])
    b = next(b for b, z, _ in cands if T(stop["utc"]) == feed.t_close(b))
    assert led["position"] is None
    pos = tsmom_pos(rw(60, 21))
    if pos[b] != 0:                                  # Position zum Close DIESER Bar geschlossen
        last = led["trades"][-1]
        assert T(last["exit_close_utc"]) == feed.t_close(b) and last["exit_price"] == rw(60, 21)[b]
        assert "Drift-Kill" in last["reason_exit"]
    assert all(T(t["exit_close_utc"]) <= feed.t_close(b) for t in led["trades"])
    assert "DRIFT-KILL" in capfd.readouterr().err
    desk = nightly.load_desk(cfg)["strategies"]["d1"]
    assert desk["stage"] == "match"
    assert set(desk["paper_stopped"]) >= {"utc", "reason"}
    h = desk["history"][-1]
    assert h["from"] == "match" and h["to"] == "match" and h["reason"].startswith("drift-kill")


def test_many_small_ticks_equal_one_big_tick_with_drift_kill(tmp_path):
    wf = _wf_for_z(-6.0)
    roots = {"big": [19, 49], "small": [19] + list(range(20, 50))}
    cfgs = {}
    for name, ks in roots.items():
        cfg = make_cfg(tmp_path / name)
        feed = Feed({"BTC": rw(60, 21), "ETH": rw(60, 22)})
        write_desk(cfg, entry("d1", "BTC", wf=wf), entry("e2", "ETH"))
        for k in ks:
            tick(cfg, feed, k)
        cfgs[name] = cfg
    a, b = cfgs["big"], cfgs["small"]
    assert ledger(a, "d1")["status"] == "stopped"
    for sid in ("d1", "e2"):
        assert ledger(a, sid) == ledger(b, sid), sid
    pa, pb = portfolio(a), portfolio(b)
    pa.pop("last_tick_utc", None)
    pb.pop("last_tick_utc", None)
    assert pa == pb
    da, db = (nightly.load_desk(c)["strategies"]["d1"] for c in (a, b))
    assert da["stage"] == db["stage"] == "paper"
    assert da["paper_stopped"]["reason"] == db["paper_stopped"]["reason"]
    assert [h["reason"] for h in da["history"]] == [h["reason"] for h in db["history"]]


def test_no_drift_kill_when_z_positive_and_unit_returns_match_engine(tmp_path):
    wf = _wf_for_z(+6.0)
    cfg, feed, res, r_exp = _drift_setup(tmp_path, wf, 49)
    led = ledger(cfg, "d1")
    assert led["status"] == "active" and "d1" not in list(res.stopped)
    assert same_r(r_values(led), r_exp), (r_values(led)[:5], r_exp[:5])
    assert "paper_stopped" not in nightly.load_desk(cfg)["strategies"]["d1"]


def test_no_z_kill_below_min_bars(tmp_path):
    wf = dict(_wf_for_z(-6.0), mean=1.0)          # z extrem negativ, aber nur ~10 Paper-Bars
    cfg, feed, res, r_exp = _drift_setup(tmp_path, wf, 29)
    assert len(r_exp) < cfg.paper.drift_min_bars - 1
    assert ledger(cfg, "d1")["status"] == "active"


def test_drift_kill_drawdown_over_1_5x_wf(tmp_path, capfd):
    cfg = make_cfg(tmp_path)
    closes = [100.0 + i for i in range(10)] + [111.0, 112.0, 108.0, 109.0, 110.0, 111.0]
    pos = tsmom_pos(closes)
    assert list(pos[10:14]) == [1, 1, 1, 1]
    feed = Feed({"BTC": closes})
    wf = dict(LENIENT_WF, max_drawdown=0.01)       # Schwelle 1.5 %, z-Regel greift nicht (n < 20)
    write_desk(cfg, entry("d2", wf=wf))
    tick(cfg, feed, 9)
    res = tick(cfg, feed, 14)
    r_exp = engine.unit_returns(np.asarray(closes[10:15]), pos[10:15], cfg.engine, "4h")[:-1]
    kill = _first_kill(r_exp, wf, 10, cfg.paper, False)
    assert kill is not None and kill[0] == 12        # Drawdown erst nach Bar 12 > 1.5 %
    assert _first_kill(r_exp, wf, 10, cfg.paper, True)[0] == 12
    led = ledger(cfg, "d2")
    assert led["status"] == "stopped" and "d2" in res.stopped
    assert T(led["stop"]["utc"]) == feed.t_close(12)
    assert led["stop"]["dd"] == pytest.approx(kill[2], rel=1e-9)
    assert led["position"] is None and len(led["trades"]) == 1
    last = led["trades"][-1]
    assert (last["side"], last["entry_price"], last["exit_price"]) == (1, 111.0, 108.0)
    assert T(last["exit_close_utc"]) == feed.t_close(12)
    assert "Drift-Kill" in last["reason_exit"]
    q = abs(last["qty"])
    assert last["fees"] == pytest.approx(COST * q * 111.0 + COST * q * 108.0, rel=1e-9)
    err = capfd.readouterr().err
    assert "!!! DRIFT-KILL d2" in err and err.isascii()
    desk = nightly.load_desk(cfg)["strategies"]["d2"]
    assert desk["stage"] == "paper" and "paper_stopped" in desk
    tick(cfg, feed, 15)                              # gestoppt -> kein neuer Handel
    led = ledger(cfg, "d2")
    assert led["status"] == "stopped" and led["position"] is None and len(led["trades"]) == 1
    assert nightly.load_desk(cfg)["strategies"]["d2"]["stage"] == "paper"


# ---------------------------------------------------------------------------
# Stufen, Fehler, Dateien
# ---------------------------------------------------------------------------
def test_only_active_stages_are_traded(tmp_path):
    cfg = make_cfg(tmp_path)
    feed = Feed({"BTC": 100.0 + np.arange(20)})
    stages = {"p/BTC:1": "paper", "m": "match", "ls": "live_small", "f": "full", "l": "lab", "r": "retired"}
    write_desk(cfg, *[entry(sid, stage=st) for sid, st in stages.items()])
    tick(cfg, feed, 9)
    tick(cfg, feed, 10)
    paper = _paper()
    for sid, st in stages.items():
        p = Path(paper.ledger_path(cfg, sid))
        if st in ("lab", "retired"):
            assert not p.exists() and sid not in feed.calls, sid
        else:
            assert ledger(cfg, sid)["position"] is not None, sid
            assert ledger(cfg, sid)["id"] == sid
    for p in (tmp_path / "state" / "paper").iterdir():
        assert re.fullmatch(r"[A-Za-z0-9._-]+", p.name), p.name


def test_ledger_path_safe_and_collision_free(tmp_path):
    paper = _paper()
    cfg = make_cfg(tmp_path)
    p = Path(paper.ledger_path(cfg, "BTC/USDT:tsmom n=5"))
    assert p.parent == tmp_path / "state" / "paper" and p.suffix == ".json"
    assert re.fullmatch(r"[A-Za-z0-9._-]+\.json", p.name), p.name
    names = {Path(paper.ledger_path(cfg, s)).name for s in ("a/b", "a:b", "a_b")}
    assert len(names) == 3, names


def test_data_error_of_one_strategy_does_not_stop_others(tmp_path):
    cfg = make_cfg(tmp_path)
    feed = Feed({"BTC": rw(40, 9), "BAD": rw(40, 10)})
    write_desk(cfg, entry("a-btc", "BTC"), entry("z-bad", "BAD"))
    tick(cfg, feed, 19)
    feed.fail.add("BAD")
    res = tick(cfg, feed, 30)
    assert T(ledger(cfg, "a-btc")["last_close_utc"]) == feed.t_close(30)
    assert res.errors or any("z-bad" in str(e) for e in res.events)


def test_corrupt_ledger_raises_dataerror_and_is_not_overwritten(tmp_path):
    paper = _paper()
    cfg = make_cfg(tmp_path)
    feed = Feed({"BTC": rw(40, 13)})
    write_desk(cfg, entry("s1"))
    tick(cfg, feed, 19)
    path = Path(paper.ledger_path(cfg, "s1"))
    path.write_text("{kaputt", encoding="utf-8")
    with pytest.raises(DataError):
        paper.load_ledger(cfg, "s1")
    try:
        res = tick(cfg, feed, 30)
        failed = res.exit_code != 0
    except DataError:
        failed = True
    assert failed
    assert path.read_text(encoding="utf-8") == "{kaputt"


def test_open_journal_is_applied_first_on_next_tick(tmp_path, monkeypatch):
    """Vertragsaenderung M1: Absturz nach dem atomaren Journal-Schreiben (vor dem Anwenden)."""
    import os
    series = {"BTC": rw(60, 31), "ETH": rw(60, 32)}
    ref = _run_ticks(tmp_path / "ref", [19, 45], series)          # sauberer Referenzlauf
    cfg = _run_ticks(tmp_path / "b", [19], series)
    paper_dir = tmp_path / "b" / "state" / "paper"
    before = {sid: ledger_bytes(cfg, sid) for sid in ("a-btc", "b-eth")}
    real = os.replace
    seen = {"journal": False}

    def crashing_replace(src, dst, *a, **kw):
        if Path(dst).name == "journal.json":
            real(src, dst, *a, **kw)
            seen["journal"] = True
            return None
        if seen["journal"]:
            raise OSError("simulierter Absturz nach dem Journal")
        return real(src, dst, *a, **kw)

    monkeypatch.setattr(os, "replace", crashing_replace)
    try:
        tick(cfg, Feed(series), 45)
    except OSError:
        pass
    monkeypatch.setattr(os, "replace", real)
    assert seen["journal"] and (paper_dir / "journal.json").exists(), "kein atomares Journal-Schreiben beobachtet"
    assert {sid: ledger_bytes(cfg, sid) for sid in before} == before
    # KILL: offenes Journal bleibt liegen, nichts aendert sich
    kill = tmp_path / "b" / "state" / "KILL"
    kill.write_text("", encoding="utf-8")
    snap = snapshot(tmp_path / "b")
    assert tick(cfg, Feed(series), 45).exit_code == 0
    assert snapshot(tmp_path / "b") == snap
    kill.unlink()
    # naechster Tick: Provider liefert nur Bars bis 19 -> Stand 45 kann NUR aus dem Journal kommen
    short = Feed({k: v[:20] for k, v in series.items()})
    tick(cfg, short, 45)
    for sid in ("a-btc", "b-eth"):
        assert ledger(cfg, sid) == ledger(ref, sid), sid
    pa, pb = portfolio(ref), portfolio(cfg)
    pa.pop("last_tick_utc", None)
    pb.pop("last_tick_utc", None)
    assert pa == pb


# ---------------------------------------------------------------------------
# Re-Optimierung (30 Tage, Plateau-Mitte, kausal)
# ---------------------------------------------------------------------------
def _reopt_expected(feed, closes, t, cfg, axes):
    base = strategies.get("tsmom")
    tmpl = base
    if axes:
        ax = {k: tuple(axes[k]) for k in base.axes}
        tmpl = dataclasses.replace(base, axes=ax, defaults={k: v[len(v) // 2] for k, v in ax.items()})
    tc = feed.t_close(t)
    lb = timedelta(days=cfg.paper.reopt_lookback_days)
    idx = [i for i in range(t + 1) if feed.t_open(i) >= tc - lb]
    df = feed.bars("BTC", closes).df.iloc[idx[0]:t + 1].copy()
    chosen = sweep_mod.sweep(Bars(df, "BTC", feed.tf, "synthetic"), tmpl, cfg.engine, cfg.sweep).chosen_params
    return {k: float(v) for k, v in chosen.items()}


def _reopt_run(root, closes, axes):
    cfg = make_cfg(root)
    cfg.paper.reopt_min_days, cfg.paper.reopt_lookback_days = 60, 80
    feed = Feed({"BTC": closes}, tf="1d", start=datetime(2025, 1, 1, tzinfo=UTC))
    write_desk(cfg, entry("ro", params={"n": 10}, tf="1d", axes=axes))
    tick(cfg, feed, 119)
    tick(cfg, feed, 169)
    return cfg, feed, ledger(cfg, "ro")


@pytest.mark.parametrize("axes", [None, {"n": [5, 10, 20, 30]}])
def test_reopt_every_30_days_causal(tmp_path, axes):
    # Seed 1: die Wahl unterscheidet sich je Gitter, Fenster und (nicht-)kausaler Rechnung
    closes = make_synthetic("1d", 170, 1, 0.5)["close"].to_numpy(dtype=np.float64)
    cfg, feed, led = _reopt_run(tmp_path / "a", closes, axes)
    hist = led["reopt_history"]
    assert [T(h["close_utc"]) for h in hist] == [feed.t_close(119), feed.t_close(149)], hist
    for h, t in zip(hist, (119, 149)):
        assert {k: float(v) for k, v in h["new"].items()} == _reopt_expected(feed, closes, t, cfg, axes), h
        if axes:
            assert h["new"]["n"] in axes["n"]
    assert {k: float(v) for k, v in led["params"].items()} == {k: float(v) for k, v in hist[-1]["new"].items()}
    assert T(led["last_reopt_close_utc"]) == feed.t_close(149)
    # kausal: Bars NACH der Re-Opt-Bar 149 veraendern -> gleiche neue params
    changed = closes.copy()
    changed[150:] = changed[150:] * np.linspace(1.0, 2.5, 20)
    _, _, led_b = _reopt_run(tmp_path / "b", changed, axes)
    assert [(h["close_utc"], h["new"]) for h in led_b["reopt_history"]] == [(h["close_utc"], h["new"]) for h in hist]
