"""Tests fuer die Risikoschicht (risk.py) und den leeren Live-Adapter (live.py) - SPEC 0/9, Phase 7a."""

from __future__ import annotations

import ast
import datetime as dt
import math
from dataclasses import replace
from pathlib import Path

import pytest

from strategy_desk import live, risk
from strategy_desk.config import Config, PaperConfig
from strategy_desk.net import DataError

UTC = dt.timezone.utc
PC = PaperConfig()


def _cfg(root: Path) -> Config:
    cfg = Config()
    cfg.paths.root = root
    return cfg


# ---------------------------------------------------------------- Positionsgroesse

def test_notional_default_is_ten_percent():
    # min(10 % * 10000, 1 % * 10000 / 5 %) = min(1000, 2000) = 1000
    assert risk.position_notional(10000.0, PC) == pytest.approx(1000.0)
    assert risk.position_notional(12345.0, PC) == pytest.approx(1234.5)


def test_notional_risk_rule_binds_with_large_worst_case_move():
    pc = replace(PC, worst_case_move=0.20)  # 1 % / 20 % = 5 % < 10 %
    assert risk.position_notional(10000.0, pc) == pytest.approx(500.0)
    pc = replace(PC, worst_case_move=0.10)  # 1 % / 10 % = 10 % == 10 % -> beides gleich
    assert risk.position_notional(10000.0, pc) == pytest.approx(1000.0)


def test_notional_capital_rule_binds_and_variants():
    pc = replace(PC, risk_frac_capital=0.25)  # min(25 %, 20 %) = 20 %
    assert risk.position_notional(10000.0, pc) == pytest.approx(2000.0)
    pc = replace(PC, risk_frac_capital=0.05)  # min(5 %, 20 %) = 5 %
    assert risk.position_notional(10000.0, pc) == pytest.approx(500.0)
    pc = replace(PC, max_risk_per_trade=0.002)  # 0.2 % / 5 % = 4 %
    assert risk.position_notional(10000.0, pc) == pytest.approx(400.0)


@pytest.mark.parametrize("eq", [0.0, -1.0, -10000.0, 0])
def test_notional_zero_for_non_positive_equity(eq):
    assert risk.position_notional(eq, PC) == 0.0


@pytest.mark.parametrize("eq", [float("nan"), float("inf"), float("-inf"), None, "1000", True])
def test_notional_rejects_invalid_equity(eq):
    with pytest.raises(ValueError):
        risk.position_notional(eq, PC)


def test_notional_rejects_zero_worst_case_move():
    with pytest.raises(ValueError):
        risk.position_notional(10000.0, replace(PC, worst_case_move=0.0))


def test_notional_accepts_numpy_floats():
    np = pytest.importorskip("numpy")
    assert risk.position_notional(np.float64(10000.0), PC) == pytest.approx(1000.0)
    assert isinstance(risk.position_notional(np.float64(10000.0), PC), float)


# ---------------------------------------------------------------- Positionslimit

def test_can_open_position_limit():
    assert PC.max_open_positions == 5
    assert all(risk.can_open(n, PC) for n in range(5))
    assert not risk.can_open(5, PC)
    assert not risk.can_open(6, PC)
    assert risk.can_open(1, replace(PC, max_open_positions=2))
    assert not risk.can_open(2, replace(PC, max_open_positions=2))


@pytest.mark.parametrize("n", [-1, 1.5, None, True])
def test_can_open_rejects_invalid(n):
    with pytest.raises(ValueError):
        risk.can_open(n, PC)


def test_check_limits_text():
    assert risk.check_limits_text(4, PC) == ""
    assert risk.check_limits_text(5, PC) == "Positionslimit (5) erreicht - kein Einstieg"
    assert risk.check_limits_text(3, replace(PC, max_open_positions=3)) == "Positionslimit (3) erreicht - kein Einstieg"


# ---------------------------------------------------------------- Kill-Switch

def test_kill_path_and_file(tmp_path):
    cfg = _cfg(tmp_path)
    assert risk.kill_path(cfg) == tmp_path / "state" / "KILL"
    assert not risk.kill_active(cfg)  # state/ existiert noch nicht -> kein Fehler
    assert not (tmp_path / "state").exists()  # reine Pruefung legt nichts an
    (tmp_path / "state").mkdir()
    assert not risk.kill_active(cfg)
    risk.kill_path(cfg).write_text("", encoding="utf-8")
    assert risk.kill_active(cfg)
    risk.kill_path(cfg).unlink()
    assert not risk.kill_active(cfg)
    risk.kill_path(cfg).mkdir()  # auch ein Ordner namens KILL stoppt alles (fail-safe)
    assert risk.kill_active(cfg)


def test_kill_alarm_text_is_ascii():
    assert risk.KILL_ALARM == "KILL aktiv (state/KILL) - paper-tick gestoppt, nichts gebucht"
    assert risk.KILL_ALARM.isascii()


# ---------------------------------------------------------------- Tagesverlust

def _t(day, hour=0, minute=0, tz=UTC):
    return dt.datetime(2026, 3, day, hour, minute, tzinfo=tz)


def test_first_call_creates_day_with_equity_before():
    st, newly = risk.day_step(None, _t(10, 5), 10000.0, 9950.0, PC)
    assert st == risk.DayState("2026-03-10", 10000.0, False, "")
    assert newly is False


def test_daily_loss_locks_and_exact_boundary_locks():
    start = 10000.0
    day = risk.DayState("2026-03-10", start)
    limit = start * (1 - PC.max_daily_loss)  # 9700
    st, newly = risk.day_step(day, _t(10, 6), 9800.0, limit + 0.01, PC)
    assert not st.locked and not newly
    st, newly = risk.day_step(day, _t(10, 6), 9800.0, limit, PC)  # genau gleich -> Sperre (<=)
    assert st.locked and newly
    assert st.start_equity == start and st.utc_date == "2026-03-10"
    assert "9700.00" in st.lock_reason and "10000.00" in st.lock_reason
    assert "2026-03-11 00:00 UTC" in st.lock_reason
    assert st.lock_reason.isascii()
    st2, newly2 = risk.day_step(day, _t(10, 6), 9800.0, 9000.0, PC)
    assert st2.locked and newly2
    assert not day.locked  # Eingabe wird nicht veraendert (rein funktional)


def test_lock_stays_same_day_and_releases_at_next_utc_midnight():
    st, newly = risk.day_step(risk.DayState("2026-03-10", 10000.0), _t(10, 8), 9900.0, 9600.0, PC)
    assert st.locked and newly
    reason = st.lock_reason
    # gleicher Tag: bleibt gesperrt, auch wenn sich die Equity erholt; nicht erneut "newly"
    st, newly = risk.day_step(st, _t(10, 23, 59), 9600.0, 11000.0, PC)
    assert st.locked and not newly and st.lock_reason == reason
    st, newly = risk.day_step(st, _t(10, 23, 59), 9600.0, 9000.0, PC)
    assert st.locked and not newly
    # 00:00 UTC des Folgetags: neuer Tag, frei, start_equity = Equity vor dem Mark-to-Market
    st, newly = risk.day_step(st, _t(11, 0, 0), 9650.0, 9640.0, PC)
    assert st == risk.DayState("2026-03-11", 9650.0, False, "")
    assert not newly


def test_new_day_can_lock_immediately_and_resets_baseline():
    st, _ = risk.day_step(risk.DayState("2026-03-10", 10000.0), _t(10, 12), 10000.0, 9800.0, PC)
    assert not st.locked
    # neuer Tag: Basis ist 9800 (Ende Vortag), 9800 * 0.97 = 9506
    st, newly = risk.day_step(st, _t(11, 1), 9800.0, 9600.0, PC)
    assert not st.locked and not newly  # gegen alte Basis 10000 waere das unter 9700 - gilt aber nicht mehr
    st, newly = risk.day_step(st, _t(12, 1), 9600.0, 9600.0 * (1 - PC.max_daily_loss), PC)
    assert st.locked and newly and st.utc_date == "2026-03-12" and st.start_equity == 9600.0


def test_day_boundary_is_strict_utc():
    berlin_winter = dt.timezone(dt.timedelta(hours=1))
    ny = dt.timezone(dt.timedelta(hours=-5))
    # 2026-03-11 00:30 in UTC+1 ist noch 2026-03-10 23:30 UTC -> gleicher (gesperrter) Tag
    locked = risk.DayState("2026-03-10", 10000.0, True, "x")
    st, _ = risk.day_step(locked, dt.datetime(2026, 3, 11, 0, 30, tzinfo=berlin_winter), 9000.0, 9000.0, PC)
    assert st.locked and st.utc_date == "2026-03-10"
    # 2026-03-10 19:00 in UTC-5 ist schon 2026-03-11 00:00 UTC -> neuer Tag, frei
    st, _ = risk.day_step(locked, dt.datetime(2026, 3, 10, 19, 0, tzinfo=ny), 9000.0, 9000.0, PC)
    assert not st.locked and st.utc_date == "2026-03-11"
    # naive datetime gilt als UTC (nie lokale Rechnerzeit)
    st, _ = risk.day_step(locked, dt.datetime(2026, 3, 10, 23, 59, 59), 9000.0, 9000.0, PC)
    assert st.locked
    st, _ = risk.day_step(locked, dt.datetime(2026, 3, 11, 0, 0), 9000.0, 9000.0, PC)
    assert not st.locked
    assert risk.utc_date(dt.datetime(2026, 3, 11, 0, 30, tzinfo=berlin_winter)) == "2026-03-10"


def test_day_step_accepts_pandas_timestamp():
    pd = pytest.importorskip("pandas")
    locked = risk.DayState("2026-03-10", 10000.0, True, "x")
    st, _ = risk.day_step(locked, pd.Timestamp("2026-03-10 23:00", tz="UTC"), 9000.0, 9000.0, PC)
    assert st.locked
    st, _ = risk.day_step(locked, pd.Timestamp("2026-03-11 00:00", tz="UTC"), 9000.0, 9000.0, PC)
    assert not st.locked


def test_late_bar_with_earlier_date_never_unlocks():
    locked = risk.DayState("2026-03-10", 10000.0, True, "x")
    st, newly = risk.day_step(locked, _t(9, 22), 9000.0, 12000.0, PC)
    assert st == locked and not newly


def test_day_step_rejects_invalid_inputs():
    with pytest.raises(ValueError):
        risk.day_step(None, "2026-03-10", 1.0, 1.0, PC)
    with pytest.raises(ValueError):
        risk.day_step(None, _t(10), float("nan"), 1.0, PC)
    with pytest.raises(ValueError):
        risk.day_step(None, _t(10), 1.0, float("inf"), PC)


def test_daystate_roundtrip_and_corrupt_data():
    st = risk.DayState("2026-03-10", 9876.5, True, "Tagesverlust-Sperre ...")
    d = st.to_dict()
    assert d == {"utc_date": "2026-03-10", "start_equity": 9876.5, "locked": True,
                 "lock_reason": "Tagesverlust-Sperre ..."}
    assert risk.DayState.from_dict(d) == st
    assert risk.DayState.from_dict({"utc_date": "2026-03-10", "start_equity": 1, "locked": False}) == \
        risk.DayState("2026-03-10", 1.0, False, "")
    bad = [
        None,
        [],
        {"utc_date": "2026-03-10", "start_equity": 1.0},
        {"utc_date": "10.03.2026", "start_equity": 1.0, "locked": False},
        {"utc_date": "2026-3-10", "start_equity": 1.0, "locked": False},
        {"utc_date": "2026-03-10", "start_equity": "1", "locked": False},
        {"utc_date": "2026-03-10", "start_equity": math.nan, "locked": False},
        {"utc_date": "2026-03-10", "start_equity": 1.0, "locked": "no"},
        {"utc_date": "2026-03-10", "start_equity": 1.0, "locked": False, "lock_reason": 5},
    ]
    for b in bad:
        with pytest.raises(DataError):
            risk.DayState.from_dict(b)


# ---------------------------------------------------------------- Live-Adapter

MSG = "Live-Ausfuehrung ist nicht Teil dieses Projekts (SPEC 0/9) - nur Paper-Trading."


@pytest.mark.parametrize("method", ["place_order", "cancel_order", "get_positions", "get_balance"])
def test_live_adapter_every_method_raises(method):
    adapter = live.LiveAdapter()
    with pytest.raises(live.LiveTradingNotSupported) as exc:
        getattr(adapter, method)()
    assert str(exc.value) == MSG
    with pytest.raises(RuntimeError):
        getattr(adapter, method)("BTC", side="buy", qty=1.0)


def test_live_message_and_exception_type():
    assert live.LIVE_NOT_SUPPORTED_MESSAGE == MSG
    assert MSG.isascii()
    assert issubclass(live.LiveTradingNotSupported, RuntimeError)
    assert str(live.LiveTradingNotSupported()) == MSG


def test_live_and_risk_modules_have_no_network_or_keys():
    root = Path(risk.__file__).resolve().parent
    for name in ("live.py", "risk.py"):
        src = (root / name).read_text(encoding="utf-8")
        assert src.isascii(), name
        imported = set()
        for node in ast.walk(ast.parse(src)):
            if isinstance(node, ast.Import):
                imported.update(a.name.split(".")[0] for a in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
                imported.add(node.module.split(".")[0])
        assert not imported & {"requests", "urllib", "http", "socket", "os"}, (name, imported)
        assert "API_KEY" not in src and "getenv" not in src and "environ" not in src
