"""Tests fuer status (Phase 7b): handgebaute desk.json + Ledger in einem tmp-Root, kein Netz."""
from __future__ import annotations

import json
import math
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from strategy_desk import cli, paper, status
from strategy_desk.config import Config
from strategy_desk.net import DataError

NOW = datetime(2026, 12, 3, 12, 0, 0, tzinfo=timezone.utc)
LONG_ID = "ETH|ema_cross|fast=10,mult=1.5,slow=50"


def iso(dt):
    return dt.strftime("%Y-%m-%dT%H:%M:%SZ")


def ago(days, hours=0):
    return iso(NOW - timedelta(days=days, hours=hours))


def make_cfg(root) -> Config:
    c = Config()
    c.paths.root = Path(root)
    return c


@pytest.fixture
def cfg(tmp_path):
    return make_cfg(tmp_path)


def entry(sid, stage, *, since_days=3, wf=None, recheck=None, stopped=None):
    e = {"id": sid, "symbol": sid.split("|")[0], "template": "ema_cross", "params": {}, "tf": "4h",
         "source": "synthetic", "stage": stage, "stage_since_utc": ago(since_days, 1), "history": [],
         "created_utc": ago(60), "last_confirmed_utc": ago(60),
         "wf": wf if wf is not None else {"mean": 0.001, "std": 0.01, "max_drawdown": 0.1}}
    if recheck is not None:
        e["last_recheck"] = recheck
    if stopped is not None:
        e["paper_stopped"] = {"utc": ago(1), "reason": stopped}
    return e


def write_desk(cfg, entries):
    p = Path(cfg.paths.state) / "desk.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps({"schema": 1, "updated_utc": None, "strategies": {e["id"]: e for e in entries}}),
                 encoding="utf-8")


def write_ledger(cfg, sid, returns, *, realized=0.0, position=None, last_price=100.0, stopped=None):
    led = {"schema": 1, "id": sid, "symbol": sid.split("|")[0], "template": "ema_cross", "tf": "4h",
           "source": "synthetic", "status": "stopped" if stopped else "active",
           "stop": {"utc": ago(1), "reason": stopped, "z": -3.5, "dd": 0.05} if stopped else None,
           "params": {}, "params_since_close_utc": ago(20), "last_reopt_close_utc": None, "reopt_history": [],
           "started_close_utc": ago(20), "last_close_utc": ago(0, 4), "last_price": last_price,
           "last_pos": 1 if position else 0, "prev_pos": 0, "entry_blocked": None, "position": position,
           "realized_pnl": realized, "fees_paid": 0.0, "funding_paid": 0.0, "trades": [], "events": [],
           "unit_returns": [{"close_utc": ago(0, 4 * (i + 1)), "r": r} for i, r in enumerate(returns)]}
    p = paper.ledger_path(cfg, sid)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(led), encoding="utf-8")


def write_portfolio(cfg, *, day=None, capital=10000.0, last_tick=None):
    p = paper.portfolio_path(cfg)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps({"schema": 1, "capital": capital, "last_tick_utc": last_tick, "day": day}),
                 encoding="utf-8")


def snapshot(root: Path):
    return {str(p.relative_to(root)): p.read_bytes() for p in sorted(root.rglob("*")) if p.is_file()}


RET_A = [0.01, -0.005, 0.02, -0.01]
RET_B = [0.002, -0.004] * 12 + [-0.03]  # 25 Returns


def scenario(cfg):
    pos = {"side": 1, "qty": 2.0, "entry_price": 100.0, "entry_close_utc": ago(2), "notional": 200.0,
           "fees": 0.1, "funding": 0.0, "reason_entry": "x"}
    write_desk(cfg, [
        entry("AAA|ema_cross|f=1", "paper", since_days=3,
              recheck={"utc": ago(2), "passed": True, "reason": "ok"}),
        entry("BBB|ema_cross|f=1", "match", since_days=10, stopped="Drift-z -3.50 < -3.00",
              recheck={"utc": ago(10), "passed": False, "reason": "Gate 3"}),
        entry("CCC|ema_cross|f=1", "lab", since_days=0),
        entry("DDD|ema_cross|f=1", "retired", since_days=5),
        entry(LONG_ID, "live_small", since_days=1),
        entry("ZZZ|ema_cross|f=1", "weltraum", since_days=1),
    ])
    write_ledger(cfg, "AAA|ema_cross|f=1", RET_A, realized=5.0, position=pos, last_price=110.0)
    write_ledger(cfg, "BBB|ema_cross|f=1", RET_B, realized=-10.0, stopped="Drift-z -3.50 < -3.00")
    write_portfolio(cfg, day={"utc_date": "2026-12-03", "start_equity": 10000.0, "locked": True,
                              "lock_reason": "Tagesverlust 3.1 %"}, last_tick=ago(0, 3))


def test_rows_numbers_sorting_and_na(cfg):
    scenario(cfg)
    res = status.collect_status(cfg, now=NOW)
    ids = [r.sid for r in res.rows]
    assert ids == ["CCC|ema_cross|f=1", "AAA|ema_cross|f=1", "BBB|ema_cross|f=1", LONG_ID,
                   "DDD|ema_cross|f=1", "ZZZ|ema_cross|f=1"]
    rows = {r.sid: r for r in res.rows}

    a = rows["AAA|ema_cross|f=1"]
    assert a.days_in_stage == 3 and a.status == "aktiv" and a.n_returns == 4
    assert a.paper_pf == pytest.approx(0.03 / 0.015)
    assert a.paper_return_pct == pytest.approx((5.0 + 2.0 * (110.0 - 100.0)) / 10000.0 * 100.0)
    mean = sum(RET_A) / 4
    assert a.drift_z == pytest.approx((mean - 0.001) / (0.01 / math.sqrt(4)))
    assert a.recheck_passed is True and not a.recheck_due

    b = rows["BBB|ema_cross|f=1"]
    gains = 0.002 * 12
    losses = 0.004 * 12 + 0.03
    assert b.paper_pf == pytest.approx(gains / losses)
    assert b.paper_return_pct == pytest.approx(-10.0 / 10000.0 * 100.0)
    assert b.drift_z == pytest.approx((sum(RET_B) / 25 - 0.001) / (0.01 / 5.0))
    assert b.status == "gestoppt" and b.stop_reason == "Drift-z -3.50 < -3.00"
    assert b.recheck_passed is False and b.recheck_due

    c = rows["CCC|ema_cross|f=1"]
    assert (c.paper_pf, c.paper_return_pct, c.drift_z, c.has_ledger) == (None, None, None, False)
    assert c.status == "lab" and c.recheck_utc is None and not c.recheck_due  # lab: kein Recheck faellig
    e = rows[LONG_ID]
    assert e.status == "aktiv (noch kein Ledger)" and e.recheck_due  # aktiv + nie -> faellig
    assert rows["DDD|ema_cross|f=1"].status == "retired"
    assert rows["ZZZ|ema_cross|f=1"].status == "unbekannte Stufe"

    assert res.equity == pytest.approx(10000.0 + 5.0 + 20.0 - 10.0)
    assert res.open_positions == 1 and res.max_open == 5
    assert res.day_lock and not res.kill and res.exit_code == 0


def test_format_table_header_ascii(cfg):
    scenario(cfg)
    Path(cfg.paths.state, "KILL").write_text(json.dumps({"utc": ago(1), "reason": "Wartung"}), encoding="utf-8")
    text = status.format_status(status.collect_status(cfg, now=NOW))
    text.encode("ascii")
    assert "Portfolio-Equity: 10015.00 (Kapital 10000.00, +0.15%)" in text
    assert "KILL: ja (seit %s, Grund: Wartung)" % ago(1) in text
    assert "Tagesverlust-Sperre: ja (UTC-Tag 2026-12-03: Tagesverlust 3.1 %)" in text
    assert "Offene Positionen: 1/5" in text
    lines = text.splitlines()
    head = [ln for ln in lines if ln.startswith(" Nr  ID")]
    assert len(head) == 1
    for col in ("ID", "Stufe", "Tage in Stufe", "Paper-PF", "Paper-Return", "Drift-z", "Letzter Recheck", "Status"):
        assert col in head[0]
    i0 = lines.index(head[0])
    assert set(lines[i0 + 1]) == {"-"}
    rows = {int(ln[:3]): ln for ln in lines[i0 + 2:i0 + 8]}
    # feste Breiten: jede Spalte beginnt in jeder Zeile an derselben Stelle
    starts = [head[0].index(c) for c in ("ID", "Stufe", "Letzter Recheck", "Status")]
    for r in rows.values():
        for k in starts:
            assert r[k - 2:k] == "  " and r[k] != " "
    a, b, c = rows[2], rows[3], rows[1]
    assert a[5:].startswith("AAA|ema_cross|f=1 ")
    assert "2.00" in a and "+0.25%" in a and "+0.55(n<20)" in a and "2026-12-01 bestanden" in a
    assert a.endswith("aktiv")
    assert b[5:].startswith("BBB|ema_cross|f=1 ") and "0.31" in b and "-0.10%" in b and "-1.58" in b
    assert "2026-11-23 durchgefallen *" in b and b.endswith("gestoppt (Drift-Kill: Drift-z -3.50 < -3.00)")
    assert "(n<" not in b
    assert c[5:].startswith("CCC|ema_cross|f=1 ")
    assert c.count("n/a") == 3 and "nie" in c and "*" not in c
    # lange ID gekuerzt, volle ID darunter kopierbar
    assert "ETH|ema_cross|fast=~" in text
    assert "  4  " + LONG_ID in lines
    assert "Recheck faellig" in text


def test_empty_or_missing_desk(cfg, capsys):
    assert status.format_status(status.collect_status(cfg, now=NOW)).endswith("keine Strategien")
    write_desk(cfg, [])
    text = status.format_status(status.collect_status(cfg, now=NOW))
    assert "keine Strategien" in text and "KILL: nein" in text and "Tagesverlust-Sperre: nein" in text
    assert cli.main(["status", "--root", str(cfg.paths.root)]) == 0
    assert "keine Strategien" in capsys.readouterr().out


def test_expired_day_lock_and_non_ascii_reason(cfg):
    write_desk(cfg, [entry("AAA|ema_cross|f=1", "paper", stopped="Größe ≥ Grenze")])
    write_ledger(cfg, "AAA|ema_cross|f=1", [])
    write_portfolio(cfg, day={"utc_date": "2026-12-02", "start_equity": 1.0, "locked": True, "lock_reason": "x"})
    res = status.collect_status(cfg, now=NOW)
    text = status.format_status(res)
    text.encode("ascii")
    assert not res.day_lock and "Tagesverlust-Sperre: nein (Sperre vom 2026-12-02" in text
    r = res.rows[0]
    assert r.paper_pf is None and r.drift_z is None and r.paper_return_pct == 0.0  # Ledger ohne Returns
    assert "Groesse >= Grenze" in text


def test_read_only(cfg):
    scenario(cfg)
    before = snapshot(Path(cfg.paths.root))
    status.format_status(status.collect_status(cfg, now=NOW))
    assert cli.main(["status", "--root", str(cfg.paths.root)]) == 0
    assert snapshot(Path(cfg.paths.root)) == before


def test_broken_files_exit_1(cfg, capsys):
    p = Path(cfg.paths.state) / "desk.json"
    p.parent.mkdir(parents=True)
    p.write_text("{kaputt", encoding="utf-8")
    with pytest.raises(DataError):
        status.collect_status(cfg, now=NOW)
    assert cli.main(["status", "--root", str(cfg.paths.root)]) == 1
    err = capsys.readouterr().err
    assert "FEHLER" in err and "desk.json" in err
    write_desk(cfg, [entry("AAA|ema_cross|f=1", "paper")])
    lp = paper.ledger_path(cfg, "AAA|ema_cross|f=1")
    lp.parent.mkdir(parents=True)
    lp.write_text("[]", encoding="utf-8")
    assert cli.main(["status", "--root", str(cfg.paths.root)]) == 1
    assert "Ledger" in capsys.readouterr().err
    assert lp.read_text(encoding="utf-8") == "[]"  # nichts ueberschrieben


def test_cli_status_table_and_help(cfg, capsys):
    scenario(cfg)
    assert "status" not in cli.PLACEHOLDERS
    assert cli.main(["status", "--root", str(cfg.paths.root)]) == 0
    out = capsys.readouterr().out
    out.encode("ascii")
    assert "Volle IDs" in out and LONG_ID in out
    assert cli.main(["status", "-h"]) == 0
    h = capsys.readouterr().out
    assert "Beispiel" in h and "status" in h


def test_status_equity_includes_archived_ledgers(tmp_path):
    """Archivierte Ledger (Reaktivierung) behalten ihren realized_pnl in der Equity."""
    import json
    from strategy_desk import status as S, paper
    from strategy_desk.config import Config
    cfg = Config()
    cfg.paths.root = tmp_path
    arch = paper.archive_dir(cfg)
    arch.mkdir(parents=True)
    led = {"schema": 1, "id": "X|tsmom|n=5", "symbol": "X", "template": "tsmom", "tf": "4h",
           "source": "synthetic", "status": "active", "stop": None, "params": {"n": 5},
           "params_since_close_utc": None, "last_reopt_close_utc": None, "reopt_history": [],
           "started_close_utc": None, "last_close_utc": "2026-01-01T00:00:00Z", "position": None,
           "realized_pnl": 123.5, "fees_paid": 0.0, "funding_paid": 0.0, "trades": [], "events": [],
           "unit_returns": [], "last_price": 100.0, "last_pos": 0, "prev_pos": 0, "entry_blocked": None}
    (arch / (paper.ledger_path(cfg, led["id"]).stem + ".20260101T000000Z.json")).write_text(
        json.dumps(led), encoding="utf-8")
    res = S.collect_status(cfg)
    assert res.equity == pytest.approx(cfg.paper.capital + 123.5)
