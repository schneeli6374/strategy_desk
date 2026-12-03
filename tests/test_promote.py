"""Tests fuer promote / kill / unkill (strategy_desk/promote.py, Phase 7b).

Kein Netz: desk.json und Ledger werden direkt geschrieben; der Reaktivierungs-Test laeuft
mit der echten Paper-Engine und einem bars_provider-Fake (Test-Template "sigvol").
"""
from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from strategy_desk import cli, nightly, paper, promote, risk, strategies
from strategy_desk.config import Config
from strategy_desk.data import Bars
from strategy_desk.strategies.base import Template

NOW = datetime(2026, 3, 1, 12, 0, tzinfo=timezone.utc)
SID = "BTC|sigvol|k=1"
T0 = datetime(2026, 1, 1, tzinfo=timezone.utc)


def _sig_positions(bars, params):
    return np.clip(np.round(bars.volume) - 2.0, -1.0, 1.0) + 0.0


SIG = Template(name="sigvol", axes={"k": (1, 2, 3)}, defaults={"k": 1}, positions=_sig_positions,
               edge="Test", who_loses="Test")


@pytest.fixture(autouse=True)
def _sig_template(monkeypatch):
    monkeypatch.setitem(strategies.REGISTRY, "sigvol", SIG)


@pytest.fixture
def cfg(tmp_path):
    c = Config()
    c.paths.root = Path(tmp_path)
    c.paper.reopt_min_days = 100000
    return c


def iso(dt):
    return dt.strftime("%Y-%m-%dT%H:%M:%SZ")


def entry(stage="paper", *, sid=SID, wf=None, since=NOW - timedelta(days=30), history=None, **extra):
    e = {"id": sid, "symbol": "BTC", "template": "sigvol", "params": {"k": 1}, "tf": "4h", "source": "synthetic",
         "idea": {"id": "i01", "edge": "", "who_loses": "", "axes": {}, "source": None},
         "stage": stage, "stage_since_utc": iso(since), "history": list(history or []),
         "created_utc": "2026-01-01T00:00:00Z", "last_confirmed_utc": "2026-01-01T00:00:00Z",
         "wf": {"mean": 0.001, "std": 0.01, "max_drawdown": 0.10} if wf is None else wf}
    e.update(extra)
    return e


def write_desk(cfg, *entries):
    nightly.save_desk(cfg, {"schema": 1, "updated_utc": None, "strategies": {e["id"]: e for e in entries}})


def make_ledger(cfg, *, sid=SID, started=NOW - timedelta(days=20), returns=None, trades=1, position=None,
                status="active", last_close=NOW - timedelta(hours=4)):
    rets = [0.001] * 30 if returns is None else list(returns)
    led = {"schema": 1, "id": sid, "symbol": "BTC", "template": "sigvol", "tf": "4h", "source": "synthetic",
           "status": status, "stop": None if status == "active" else {"utc": iso(NOW), "reason": "Drift-Kill"},
           "params": {"k": 1}, "params_since_close_utc": iso(started), "last_reopt_close_utc": None,
           "reopt_history": [], "started_close_utc": iso(started) if started else None,
           "last_close_utc": iso(last_close), "last_price": 100.0, "last_pos": 0, "prev_pos": 0,
           "entry_blocked": None, "position": position, "realized_pnl": 1.5, "fees_paid": 0.1,
           "funding_paid": 0.0, "trades": [{"n": i} for i in range(trades)], "events": [],
           "unit_returns": [{"close_utc": iso(T0 + timedelta(hours=4 * i)), "r": r} for i, r in enumerate(rets)]}
    paper.save_ledger(cfg, led)
    return led


def desk_entry(cfg, sid=SID):
    return nightly.load_desk(cfg)["strategies"][sid]


def desk_bytes(cfg):
    return nightly.desk_path(cfg).read_bytes()


def run(cfg, **kw):
    kw.setdefault("now", NOW)
    return promote.promote(cfg, SID, **kw)


def assert_ascii(text):
    text.encode("ascii")


# ---------------------------------------------------------------- paper -> match

def test_paper_to_match_ok_exactly_14_days(cfg):
    write_desk(cfg, entry("paper"))
    make_ledger(cfg, started=NOW - timedelta(days=14))
    res = run(cfg)
    assert res.ok and res.exit_code == 0 and (res.from_stage, res.to_stage) == ("paper", "match")
    st = desk_entry(cfg)
    assert st["stage"] == "match" and st["stage_since_utc"] == iso(NOW)
    h = st["history"][-1]
    assert (h["from"], h["to"], h["by"], h["utc"]) == ("paper", "match", "promote", iso(NOW))
    assert "Drift-z 0.00" in h["reason"] and "14.00 Tage" in h["reason"]
    assert_ascii(promote.format_promote(res))


def test_paper_to_match_too_short(cfg):
    write_desk(cfg, entry("paper"))
    make_ledger(cfg, started=NOW - timedelta(days=14) + timedelta(minutes=15))
    before = desk_bytes(cfg)
    res = run(cfg)
    assert not res.ok and res.exit_code == 1
    assert res.reasons == ["Paper-Dauer 13.99 Tage < 14 Tage (seit 2026-02-15T12:15:00Z)"]
    assert desk_bytes(cfg) == before


def test_paper_to_match_all_reasons_at_once(cfg):
    write_desk(cfg, entry("paper", wf={"mean": 0.001, "std": 0.01}))
    make_ledger(cfg, started=NOW - timedelta(days=2), returns=[0.0] * 5, trades=0)
    res = run(cfg)
    text = promote.format_promote(res)
    assert_ascii(text)
    assert not res.ok and len(res.reasons) == 4
    assert any("Paper-Dauer 2.00 Tage < 14" in r for r in res.reasons)
    assert any("nur 0 Trade(s)" in r and "< 1" in r for r in res.reasons)
    assert any("nur n=5 Paper-Returns < 20" in r for r in res.reasons)
    assert any("wf.max_drawdown fehlt" in r for r in res.reasons)
    assert "ABGELEHNT (paper -> match)" in text and "Nichts geaendert." in text


def test_open_position_counts_as_trade(cfg):
    write_desk(cfg, entry("paper"))
    pos = {"side": 1, "qty": 0.5, "entry_price": 100.0, "entry_close_utc": iso(NOW - timedelta(days=1)),
           "notional": 50.0, "fees": 0.0, "funding": 0.0}
    make_ledger(cfg, trades=0, position=pos)
    assert run(cfg).ok


def test_drift_z_exactly_minus_2_is_ok(cfg):
    from strategy_desk import drift

    wf = {"mean": 0.4, "std": 1.0, "max_drawdown": 0.10}
    rets = [0.0] * 25
    assert drift.drift_z(rets, 0.4, 1.0) == -2.0
    write_desk(cfg, entry("paper", wf=wf))
    make_ledger(cfg, returns=rets)
    assert run(cfg).ok


def test_drift_z_below_minus_2_rejected(cfg):
    write_desk(cfg, entry("paper", wf={"mean": 0.41, "std": 1.0, "max_drawdown": 0.10}))
    make_ledger(cfg, returns=[0.0] * 25)
    res = run(cfg)
    assert res.reasons == ["Drift-z -2.05 < -2.00 (Paper nicht konsistent mit Walk-forward, n=25)"]


def test_drift_z_not_computable(cfg):
    write_desk(cfg, entry("paper", wf={"mean": 0.001, "std": 0.0, "max_drawdown": 0.10}))
    make_ledger(cfg)
    res = run(cfg)
    assert len(res.reasons) == 1 and res.reasons[0].startswith("Drift-z nicht berechenbar (n=30")


def test_drawdown_exactly_at_limit_ok_and_above_rejected(cfg):
    from strategy_desk import drift

    rets = [0.01] * 10 + [-0.05] + [0.0] * 14
    dd = drift.paper_drawdown(rets)
    mean = float(np.mean(rets))
    cfg.paper.drift_dd_factor = 1.0
    write_desk(cfg, entry("paper", wf={"mean": mean, "std": 0.01, "max_drawdown": dd}))
    make_ledger(cfg, returns=rets)
    assert run(cfg).ok
    write_desk(cfg, entry("paper", wf={"mean": mean, "std": 0.01, "max_drawdown": dd * (1 - 1e-6)}))
    res = run(cfg)
    assert len(res.reasons) == 1 and res.reasons[0].startswith("Paper-Drawdown 4.88% > 1 x WF-Drawdown")


def test_stopped_and_missing_ledger(cfg):
    write_desk(cfg, entry("paper", paper_stopped={"utc": iso(NOW), "reason": "Drift-z -3.5 < -3"}))
    make_ledger(cfg, status="stopped")
    res = run(cfg)
    assert any("paper_stopped" in r and "Drift-z -3.5" in r for r in res.reasons)
    assert any("Ledger-Status stopped statt active" in r for r in res.reasons)
    paper.ledger_path(cfg, SID).unlink()
    write_desk(cfg, entry("paper"))
    res = run(cfg)
    assert res.reasons == ["kein Paper-Ledger vorhanden (state/paper/) - erst paper-tick laufen lassen"]


def test_approve_not_needed_note(cfg):
    write_desk(cfg, entry("paper"))
    make_ledger(cfg)
    res = run(cfg, approve=True)
    assert res.ok and res.by == "promote --approve"
    assert any("--approve nicht noetig" in n for n in res.notes)


# ---------------------------------------------------------------- --approve-Pflicht

def test_match_to_live_small_needs_approve(cfg, capsys):
    write_desk(cfg, entry("match"))
    make_ledger(cfg)
    before = desk_bytes(cfg)
    res = run(cfg)
    assert not res.ok and res.exit_code == 1
    assert res.reasons == [promote.APPROVE_TEXT % "live_small"]
    assert desk_bytes(cfg) == before
    assert cli.main(["promote", "--root", str(cfg.paths.root), "--strategy", SID]) == 1
    out = capsys.readouterr().out
    assert_ascii(out)
    assert "Echtgeld-Stufe live_small nur mit --approve" in out
    res = run(cfg, approve=True)
    assert res.ok and res.to_stage == "live_small"
    h = desk_entry(cfg)["history"][-1]
    assert h["by"] == "promote --approve" and h["reason"].startswith("ausdrueckliche Freigabe (--approve)")


def test_approve_missing_plus_inconsistent_reports_all(cfg):
    write_desk(cfg, entry("match", wf={"mean": 0.5, "std": 1.0, "max_drawdown": 0.10}))
    make_ledger(cfg)
    res = run(cfg)
    assert len(res.reasons) == 2 and res.reasons[0].startswith("Echtgeld-Stufe live_small")
    assert res.reasons[1].startswith("Drift-z ")


def test_live_small_to_full(cfg):
    write_desk(cfg, entry("live_small", since=NOW - timedelta(days=28) + timedelta(hours=1)))
    make_ledger(cfg)
    res = run(cfg, approve=True)
    assert res.reasons == ["Dauer in live_small 27.96 Tage < 28 Tage (seit 2026-02-01T13:00:00Z)"]
    write_desk(cfg, entry("live_small", since=NOW - timedelta(days=28)))
    res = run(cfg)
    assert res.reasons == [promote.APPROVE_TEXT % "full"]
    res = run(cfg, approve=True)
    assert res.ok and desk_entry(cfg)["stage"] == "full"


def test_no_skipping_with_repeated_calls(cfg):
    write_desk(cfg, entry("paper"))
    make_ledger(cfg)
    assert run(cfg, approve=True).to_stage == "match"
    assert run(cfg, approve=True).to_stage == "live_small"
    res = run(cfg, approve=True)  # live_small erst seit eben -> full abgelehnt
    assert not res.ok and res.reasons[0].startswith("Dauer in live_small 0.00 Tage < 28")
    st = desk_entry(cfg)
    assert [(h["from"], h["to"]) for h in st["history"]] == [("paper", "match"), ("match", "live_small")]


@pytest.mark.parametrize("bad", ["MATCH", "Match", "live", "", "retired "])
def test_unknown_stage_is_error(cfg, bad):
    write_desk(cfg, entry(bad))
    make_ledger(cfg)
    before = desk_bytes(cfg)
    for kw in ({}, {"approve": True}, {"retire": True}, {"retire": True, "approve": True}):
        res = run(cfg, **kw)
        assert not res.ok and res.exit_code == 1
        assert res.reasons[0].startswith("unbekannte Stufe %r" % bad)
    assert desk_bytes(cfg) == before


def test_full_and_retired_are_terminal(cfg):
    write_desk(cfg, entry("full"))
    make_ledger(cfg)
    assert run(cfg, approve=True).reasons == ["hoechste Stufe (full) - keine weitere Befoerderung"]
    write_desk(cfg, entry("retired"))
    before = desk_bytes(cfg)
    assert run(cfg, approve=True).reasons == ["retired ist endgueltig - keine Befoerderung moeglich"]
    assert run(cfg, retire=True).reasons == ["retired ist endgueltig - schon retired"]
    assert desk_bytes(cfg) == before


def test_retire(cfg):
    write_desk(cfg, entry("match"))
    make_ledger(cfg)
    res = run(cfg, retire=True, reason="Edge verfallen")
    assert res.ok and res.to_stage == "retired" and res.by == "retire"
    h = desk_entry(cfg)["history"][-1]
    assert (h["from"], h["to"], h["by"]) == ("match", "retired", "retire")
    assert h["reason"] == "manuell (promote --retire): Edge verfallen"
    assert run(cfg, approve=True).reasons == ["retired ist endgueltig - keine Befoerderung moeglich"]


def test_unknown_id(cfg):
    write_desk(cfg, entry("paper"), entry("paper", sid="ETH|sigvol|k=2"))
    res = promote.promote(cfg, "BTC|sigvol", now=NOW)  # Praefix gilt nicht
    assert not res.ok and res.exit_code == 1
    assert "unbekannte Strategie-ID 'BTC|sigvol'" in res.reasons[0]
    assert "BTC|sigvol|k=1, ETH|sigvol|k=2" in res.reasons[0] and "status" in res.reasons[0]


def test_kill_blocks_promote_but_not_retire(cfg):
    write_desk(cfg, entry("paper"))
    make_ledger(cfg)
    promote.kill(cfg, reason="Test", now=NOW)
    res = run(cfg)
    assert res.reasons == [promote.KILL_REJECT]
    write_desk(cfg, entry("match"))
    res = run(cfg, approve=True)
    assert res.reasons == [promote.KILL_REJECT]
    promote.unkill(cfg, now=NOW)
    assert run(cfg, approve=True).ok
    promote.kill(cfg, now=NOW)
    assert run(cfg, retire=True).ok


def test_promote_calls_load_state_first(cfg, monkeypatch):
    write_desk(cfg, entry("paper"))
    make_ledger(cfg)
    calls = []
    orig = paper.load_state
    monkeypatch.setattr(paper, "load_state", lambda c: calls.append(1) or orig(c))
    run(cfg)
    assert calls == [1]


# ---------------------------------------------------------------- lab -> paper (Reaktivierung)

DEMOTE = {"utc": "2026-02-10T00:00:00Z", "from": "paper", "to": "lab", "reason": "recheck: Gate 3", "by": "recheck"}


def test_lab_to_paper_needs_newer_confirmation(cfg):
    reconf = {"utc": "2026-02-10T00:00:00Z", "from": "lab", "to": "lab", "reason": "nightly: erneut bestaetigt"}
    write_desk(cfg, entry("lab", history=[DEMOTE, reconf], last_confirmed_utc="2026-02-10T00:00:00Z"))
    res = run(cfg)
    assert not res.ok
    assert res.reasons == ["erst neue Bestaetigung durch nightly noetig (letzte Bestaetigung 2026-02-10T00:00:00Z "
                           "ist nicht neuer als die Herabstufung nach lab 2026-02-10T00:00:00Z)"]
    write_desk(cfg, entry("lab", history=[DEMOTE], last_confirmed_utc="2026-02-10T00:00:01Z"))
    res = run(cfg)
    assert res.ok and res.to_stage == "paper" and res.by == "promote"


def test_lab_to_paper_rejects_open_position(cfg):
    write_desk(cfg, entry("lab", history=[DEMOTE], last_confirmed_utc="2026-02-11T00:00:00Z"))
    pos = {"side": -1, "qty": -0.5, "entry_price": 100.0, "entry_close_utc": iso(NOW - timedelta(days=1)),
           "notional": 50.0, "fees": 0.0, "funding": 0.0}
    make_ledger(cfg, position=pos)
    res = run(cfg)
    assert len(res.reasons) == 1 and "offene Position" in res.reasons[0]
    assert paper.ledger_path(cfg, SID).exists()


def _bars(n, start=T0):
    idx = pd.DatetimeIndex([pd.Timestamp(start) + pd.Timedelta(hours=4 * k) for k in range(n)], name="t")
    c = 100.0 + np.arange(n, dtype=float)
    sig = np.where(np.arange(n) % 6 < 3, 1.0, -1.0)
    df = pd.DataFrame({"open": c, "high": c, "low": c, "close": c, "volume": sig + 2.0}, index=idx)
    return Bars(df, "BTC", "4h", "synthetic")


def test_reactivation_starts_fresh_without_backfill(cfg):
    prov = lambda st, c: _bars(200)  # noqa: E731
    # Ledger aus einer frueheren Paper-Phase, zuletzt bei Bar 20 gebucht, per Drift-Kill gestoppt
    old = make_ledger(cfg, status="stopped", last_close=T0 + timedelta(hours=4 * 21), trades=3)
    write_desk(cfg, entry("lab", history=[DEMOTE], last_confirmed_utc="2026-02-11T00:00:00Z",
                          paper_stopped={"utc": "2026-02-01T00:00:00Z", "reason": "Drift-Kill: z -3.4"}))
    res = run(cfg)
    assert res.ok and res.archived
    arch = Path(res.archived)
    assert arch.parent == paper.paper_dir(cfg) / "archive" and arch.name.endswith(".20260301T120000Z.json")
    assert json.loads(arch.read_text(encoding="utf-8"))["trades"] == old["trades"]
    assert not paper.ledger_path(cfg, SID).exists()
    st = desk_entry(cfg)
    assert "paper_stopped" not in st and st["stage"] == "paper"
    assert any(n.startswith("paper_stopped entfernt") for n in res.notes)
    # naechster paper-tick: frischer Ledger an der letzten geschlossenen Bar, nichts nachgeholt
    now = T0 + timedelta(hours=4 * 200)
    tick = paper.run_tick(cfg, bars_provider=prov, now=now, alarm=lambda _t: None)
    assert tick.exit_code == 0, tick.errors
    led = paper.load_ledger(cfg, SID)
    assert led["status"] == "active" and led["last_close_utc"] == iso(now)
    assert led["trades"] == [] and led["unit_returns"] == [] and led["position"] is None
    assert tick.processed_bars == 0
    assert [e["type"] for e in led["events"]][:1] == ["created"]


# ---------------------------------------------------------------- kill / unkill

def _hist(cfg):
    p = promote.kill_history_path(cfg)
    return [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines()] if p.exists() else []


def test_kill_unkill_idempotent_with_history(cfg):
    r = promote.kill(cfg, reason="Wartung", now=NOW)
    assert r.ok and r.changed and r.exit_code == 0
    assert r.text.startswith("KILL gesetzt - paper-tick bucht nichts mehr, promote gesperrt")
    kp = risk.kill_path(cfg)
    content = kp.read_bytes()
    assert json.loads(content) == {"utc": iso(NOW), "reason": "Wartung"}
    r2 = promote.kill(cfg, reason="anders", now=NOW + timedelta(hours=1))
    assert r2.ok and not r2.changed and r2.exit_code == 0 and "schon gesetzt" in r2.text
    assert kp.read_bytes() == content
    assert _hist(cfg) == [{"utc": iso(NOW), "action": "kill", "reason": "Wartung"}]
    u = promote.unkill(cfg, now=NOW + timedelta(hours=2))
    assert u.ok and u.changed and not kp.exists()
    assert "naechster paper-tick holt verpasste Bars nach" in u.text and iso(NOW) in u.text
    u2 = promote.unkill(cfg, now=NOW + timedelta(hours=3))
    assert u2.ok and not u2.changed and "nicht gesetzt" in u2.text
    assert _hist(cfg)[1:] == [{"utc": iso(NOW + timedelta(hours=2)), "action": "unkill", "since": iso(NOW)}]
    assert not list(kp.parent.glob("*.tmp"))


def test_unkill_unreadable_kill_and_directory(cfg):
    kp = risk.kill_path(cfg)
    kp.parent.mkdir(parents=True)
    kp.write_text("kaputt", encoding="utf-8")
    assert promote.unkill(cfg, now=NOW).ok and _hist(cfg)[-1]["since"] is None
    kp.mkdir()
    r = promote.unkill(cfg, now=NOW)
    assert not r.ok and r.exit_code == 1 and kp.is_dir()


def test_paper_tick_blocked_by_kill_and_free_after_unkill(cfg):
    write_desk(cfg, entry("paper"))
    prov = lambda st, c: _bars(50)  # noqa: E731
    promote.kill(cfg, now=NOW)
    t = paper.run_tick(cfg, bars_provider=prov, now=T0 + timedelta(hours=4 * 50), alarm=lambda _t: None)
    assert t.kill and not paper.ledger_path(cfg, SID).exists()
    promote.unkill(cfg, now=NOW)
    t = paper.run_tick(cfg, bars_provider=prov, now=T0 + timedelta(hours=4 * 50), alarm=lambda _t: None)
    assert not t.kill and t.exit_code == 0 and paper.ledger_path(cfg, SID).exists()


# ---------------------------------------------------------------- CLI

def test_cli_promote_kill_unkill(cfg, capsys):
    root = str(cfg.paths.root)
    write_desk(cfg, entry("paper"))
    make_ledger(cfg, started=datetime.now(timezone.utc) - timedelta(days=15))
    assert cli.main(["promote", "--root", root]) == 1
    assert "--strategy ID fehlt" in capsys.readouterr().err
    assert cli.main(["promote", "--root", root, "--strategy", SID]) == 0
    out = capsys.readouterr().out
    assert_ascii(out)
    assert "promote %s: paper -> match (by promote)" % SID in out and "desk.json gespeichert" in out
    assert cli.main(["kill", "--root", root, "--reason", "Wartung"]) == 0
    assert cli.main(["kill", "--root", root]) == 0
    assert cli.main(["promote", "--root", root, "--strategy", SID, "--approve"]) == 1
    assert "KILL aktiv - erst unkill" in capsys.readouterr().out
    assert cli.main(["unkill", "--root", root]) == 0
    assert cli.main(["unkill", "--root", root]) == 0
    assert cli.main(["promote", "--root", root, "--strategy", SID, "--retire", "--reason", "Test"]) == 0
    assert desk_entry(cfg)["stage"] == "retired"
    assert [h["action"] for h in _hist(cfg)] == ["kill", "unkill"]


def test_cli_help_examples(capsys):
    assert cli.main(["promote", "-h"]) == 0
    text = capsys.readouterr().out
    assert '--strategy "BTC|ema_cross|fast=10,mult=1.5" --approve' in text and "--retire" in text
    assert cli.main(["kill", "-h"]) == 0
    assert 'kill --reason "Wartung"' in capsys.readouterr().out
    for n in ("promote", "kill", "unkill"):
        assert n not in cli.PLACEHOLDERS


# ---- Pruefer 7b: Freigabe nur ausdruecklich
@pytest.mark.parametrize("flag", ["--a", "--appr", "--approv"])
def test_cli_rejects_abbreviated_approve(flag, capsys):
    from strategy_desk import cli
    assert cli.main(["promote", "--strategy", "X", flag]) == 2


@pytest.mark.parametrize("bad", ["false", "0", "yes", 1, 0, None])
def test_promote_requires_real_bool(tmp_path, bad):
    from strategy_desk import promote as P
    from strategy_desk.config import Config
    cfg = Config()
    cfg.paths.root = tmp_path
    with pytest.raises(TypeError):
        P.promote(cfg, "X", approve=bad)
    with pytest.raises(TypeError):
        P.promote(cfg, "X", retire=bad)
