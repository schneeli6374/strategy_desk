"""Tests fuer recheck.py (Befehl recheck, SPEC §9, Phase 7b), die Re-Check-Wrapper und die
woechentliche Scheduler-Hilfe.

Schnelle Faelle: bars_provider-Fake (kleine synthetische Bars) und gefakte Gate-Funktionen
(walkforward.gate3, gates.gate4). Ein End-to-End-Fall rechnet echtes Gate 3 + 4 auf kleinen
synthetischen Daten (train_days 365, wf_min_days 30, perm4 20, Teil-Gitter). Kein Netz.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import stat
import subprocess
import types
from datetime import datetime, timezone
from pathlib import Path, PureWindowsPath

import pytest

from strategy_desk import cli, gates, nightly, paper, recheck, risk, scheduler, walkforward
from strategy_desk.config import Config, project_root
from strategy_desk.data import Bars, make_synthetic
from strategy_desk.net import DataError

ROOT = Path(__file__).resolve().parents[1]
SH = ROOT / "run_recheck.sh"
BAT = ROOT / "run_recheck.bat"
HAVE_SH = shutil.which("sh") is not None
BPD = 6  # 4h-Bars pro Tag
NOW = datetime(2026, 12, 6, 20, 0, tzinfo=timezone.utc)
T0 = "2026-11-01T00:00:00Z"
SID = "BTC|tsmom|n=20"


def _cfg(root, perm4=20):
    cfg = Config()
    cfg.paths.root = root
    cfg.data.source = "synthetic"
    cfg.train_days = 365
    cfg.gates.wf_min_days = 30
    cfg.perm4 = perm4
    cfg.workers = 1
    return cfg.validate()


def _entry(sid=SID, stage="paper", template="tsmom", params=None, axes=None, stopped=False):
    st = {
        "id": sid, "symbol": sid.split("|")[0], "template": template, "params": params or {"n": 20},
        "tf": "4h", "source": "synthetic",
        "idea": {"id": "i01", "edge": "e", "who_loses": "w", "axes": axes if axes is not None else {"n": [10, 20, 30]},
                 "source": "builtin"},
        "stage": stage, "stage_since_utc": T0,
        "history": [{"utc": T0, "from": None, "to": stage, "reason": "nightly"}],
        "created_utc": T0, "last_confirmed_utc": T0, "run_id": "r1",
        "wf": {"mean": 0.001, "std": 0.01, "max_drawdown": 0.1}, "gates": {}, "spec_warnings": [],
    }
    if stopped:
        st["paper_stopped"] = {"utc": T0, "reason": "Drift-z -3.4 < -3"}
    return st


def _write_desk(cfg, *entries):
    desk = nightly.empty_desk()
    for e in entries:
        desk["strategies"][e["id"]] = e
    nightly.save_desk(cfg, desk)


def _desk(cfg):
    return nightly.load_desk(cfg)["strategies"]


def _bars(days=365 + 60, seed=4, symbol="BTC"):
    return Bars(make_synthetic("4h", days * BPD, seed, 0.5), symbol, "4h", "synthetic", {})


def _provider(calls=None, days=365 + 60, fail=None):
    def provider(st, cfg):
        if calls is not None:
            calls.append(st["id"])
        if fail is not None:
            raise fail
        return _bars(days=days, symbol=st["symbol"])
    return provider


def _fake_gates(monkeypatch, g3_pass=True, g4_pass=True, seen=None, hook=None):
    seen = seen if seen is not None else {}

    def gate3(full, split, template, cfg):
        seen.setdefault("g3", []).append(template)
        if hook is not None:
            hook()
        return gates.GateResult(
            gate=3, name="Walk-forward", passed=g3_pass, reason="" if g3_pass else "PF 0.91 < 1.10",
            metrics={"pf": 1.4 if g3_pass else 0.91, "sharpe": 1.1, "total_return": 0.25,
                     "profitable_folds_frac": 0.6},
            chosen_params={"n": 20}, wf=types.SimpleNamespace(value=1.234))

    def gate4(full, split, template, cfg, real_value=None, progress=None):
        seen.setdefault("g4", []).append((real_value, progress))
        p = 0.01 if g4_pass else 0.3
        return gates.GateResult(gate=4, name="WF-Permutation", passed=g4_pass,
                                reason="" if g4_pass else "p = 0.3 >= alpha 0.05", p_value=p,
                                metrics={"p_value": p, "alpha": 0.05}, n_perm=20, n_perm_done=20)

    monkeypatch.setattr(walkforward, "gate3", gate3)
    monkeypatch.setattr(gates, "gate4", gate4)
    return seen


def _run(cfg, **kw):
    kw.setdefault("bars_provider", _provider())
    kw.setdefault("now", NOW)
    kw.setdefault("progress", False)
    return recheck.run_recheck(cfg, **kw)


# ---------------------------------------------------------------- Regeln (gefakte Gates)

def test_passed_keeps_stage_and_writes_last_recheck(monkeypatch, tmp_path):
    cfg = _cfg(tmp_path)
    _write_desk(cfg, _entry(stage="match"))
    seen = _fake_gates(monkeypatch)
    res = _run(cfg)
    assert res.exit_code == 0 and not res.errors
    st = _desk(cfg)[SID]
    assert st["stage"] == "match" and st["stage_since_utc"] == T0 and len(st["history"]) == 1
    lr = st["last_recheck"]
    assert lr["utc"] == "2026-12-06T20:00:00Z" and lr["passed"] is True and lr["status"] == "bestanden"
    assert lr["g3"] == {"pf": 1.4, "sharpe": 1.1, "total_return": 0.25, "profitable_folds_frac": 0.6}
    assert lr["g4"] == {"p_value": 0.01, "alpha": 0.05, "n_perm": 20, "n_perm_done": 20}
    assert lr["spec_warnings"]  # train_days 365 / perm4 20 sind nicht SPEC
    # Gate 4 bekommt den WF-Wert aus Gate 3; Teil-Gitter aus idea.axes
    assert seen["g4"] == [(1.234, False)]
    tpl = seen["g3"][0]
    assert dict(tpl.axes) == {"n": (10, 20, 30)} and tpl.name == "tsmom@i01"
    assert not res.items[0].demoted
    text = recheck.format_recheck(res)
    text.encode("ascii")
    assert "bestanden" in text and "Exit-Code 0" in text


def test_full_grid_without_axes(monkeypatch, tmp_path):
    cfg = _cfg(tmp_path)
    _write_desk(cfg, _entry(axes={}))
    seen = _fake_gates(monkeypatch)
    assert _run(cfg).exit_code == 0
    assert seen["g3"][0].name == "tsmom" and len(seen["g3"][0].axes["n"]) > 3


def test_gate3_fail_demotes_to_lab(monkeypatch, tmp_path):
    cfg = _cfg(tmp_path)
    _write_desk(cfg, _entry(stage="live_small"))
    seen = _fake_gates(monkeypatch, g3_pass=False)
    res = _run(cfg)
    assert res.exit_code == 0  # Herabstufung ist kein Fehler
    st = _desk(cfg)[SID]
    assert st["stage"] == "lab" and st["stage_since_utc"] == "2026-12-06T20:00:00Z"
    h = st["history"][-1]
    assert h["from"] == "live_small" and h["to"] == "lab" and h["by"] == "recheck"
    assert "Gate 3" in h["reason"] and "0.91" in h["reason"] and "zurueck ins Labor" in h["reason"]
    assert "nicht SPEC-konform" in h["reason"]  # konservativ trotzdem herabgestuft
    assert st["last_recheck"]["passed"] is False and st["last_recheck"]["g4"] is None
    assert "g4" not in seen
    assert res.items[0].demoted and res.items[0].stage_after == "lab"
    assert "live_small -> lab" in recheck.format_recheck(res)


def test_gate4_fail_demotes_to_lab(monkeypatch, tmp_path):
    cfg = _cfg(tmp_path)
    _write_desk(cfg, _entry(stage="full"))
    _fake_gates(monkeypatch, g4_pass=False)
    assert _run(cfg).exit_code == 0
    st = _desk(cfg)[SID]
    assert st["stage"] == "lab" and "Gate 4" in st["history"][-1]["reason"]
    assert st["last_recheck"]["g4"]["p_value"] == 0.3


def test_drift_kill_demotes_even_if_gates_pass(monkeypatch, tmp_path):
    cfg = _cfg(tmp_path)
    _write_desk(cfg, _entry(stopped=True))
    _fake_gates(monkeypatch)
    assert _run(cfg).exit_code == 0
    st = _desk(cfg)[SID]
    assert st["stage"] == "lab"
    assert st["history"][-1]["reason"].startswith("Drift-Kill: zurueck ins Labor")
    assert st["last_recheck"]["passed"] is True  # Ergebnis trotzdem gespeichert


def test_insufficient_data_no_stage_change_exit1(monkeypatch, tmp_path):
    cfg = _cfg(tmp_path)
    _write_desk(cfg, _entry())
    seen = _fake_gates(monkeypatch)
    res = _run(cfg, bars_provider=_provider(days=200))
    assert res.exit_code == 1 and res.errors
    st = _desk(cfg)[SID]
    assert st["stage"] == "paper" and len(st["history"]) == 1
    lr = st["last_recheck"]
    assert lr["status"] == "insufficient_data" and lr["passed"] is None and lr["g3"] is None
    assert "g3" not in seen


def test_data_error_no_change_but_drift_kill_still_demotes(monkeypatch, tmp_path):
    cfg = _cfg(tmp_path)
    other = "ETH|tsmom|n=20"
    _write_desk(cfg, _entry(), _entry(sid=other, stopped=True))
    _fake_gates(monkeypatch)
    res = _run(cfg, bars_provider=_provider(fail=DataError("HTTP 500 https://x.invalid")))
    assert res.exit_code == 1 and len(res.errors) == 2
    d = _desk(cfg)
    assert d[SID]["stage"] == "paper" and d[SID]["last_recheck"]["status"] == "fehler"
    assert "HTTP 500" in d[SID]["last_recheck"]["reason"]
    assert d[other]["stage"] == "lab"  # Drift-Kill braucht keine neuen Zahlen


def test_only_active_strategies_and_exact_id(monkeypatch, tmp_path):
    cfg = _cfg(tmp_path)
    ids = {"paper": "A|tsmom|n=20", "lab": "B|tsmom|n=20", "retired": "C|tsmom|n=20", "match": "D|tsmom|n=20"}
    _write_desk(cfg, *[_entry(sid=s, stage=k) for k, s in ids.items()])
    _fake_gates(monkeypatch)
    calls = []
    assert _run(cfg, bars_provider=_provider(calls)).exit_code == 0
    assert calls == ["A|tsmom|n=20", "D|tsmom|n=20"]
    d = _desk(cfg)
    assert "last_recheck" not in d["B|tsmom|n=20"] and "last_recheck" not in d["C|tsmom|n=20"]
    calls.clear()
    assert _run(cfg, strategy="D|tsmom|n=20", bars_provider=_provider(calls)).exit_code == 0
    assert calls == ["D|tsmom|n=20"]
    res = _run(cfg, strategy="D|tsmom", bars_provider=_provider(calls))  # kein Praefix-Match
    assert res.exit_code == 1 and "A|tsmom|n=20" in res.errors[0] and calls == ["D|tsmom|n=20"]
    res = _run(cfg, strategy="B|tsmom|n=20")
    assert res.exit_code == 1 and "nur aktive" in res.errors[0]


def test_empty_desk(tmp_path):
    res = _run(_cfg(tmp_path))
    assert res.exit_code == 0 and not res.items and "keine aktiven" in recheck.format_recheck(res)


def test_kill_active_still_runs(monkeypatch, tmp_path):
    cfg = _cfg(tmp_path)
    _write_desk(cfg, _entry())
    risk.kill_path(cfg).write_text("{}", encoding="utf-8")
    _fake_gates(monkeypatch, g3_pass=False)
    res = _run(cfg)
    assert res.kill and res.exit_code == 0 and any("KILL aktiv" in n for n in res.notes)
    assert _desk(cfg)[SID]["stage"] == "lab"


def test_no_oos_usage_and_fresh_read_before_write(monkeypatch, tmp_path):
    """Aenderungen eines paper-tick waehrend der Rechnung bleiben erhalten; nie nach oben."""
    cfg = _cfg(tmp_path)
    other = "ETH|tsmom|n=20"
    _write_desk(cfg, _entry(), _entry(sid=other))

    def hook():  # simuliert paper-tick / promote --retire waehrend Gate 3 rechnet
        desk = nightly.load_desk(cfg)
        desk["strategies"][other]["paper_stopped"] = {"utc": T0, "reason": "Drawdown"}
        desk["strategies"][SID]["stage"] = "retired"
        nightly.save_desk(cfg, desk)

    _fake_gates(monkeypatch, g3_pass=False, hook=hook)
    res = _run(cfg, strategy=SID)
    assert res.exit_code == 0
    d = _desk(cfg)
    assert d[SID]["stage"] == "retired" and d[SID]["last_recheck"]["passed"] is False
    assert d[other]["paper_stopped"]["reason"] == "Drawdown"
    assert not (Path(cfg.paths.state) / "oos_usage.json").exists()


def test_open_journal_applied_first(monkeypatch, tmp_path):
    cfg = _cfg(tmp_path)
    _write_desk(cfg, _entry())
    calls = []
    real = paper.load_state

    def spy(c):
        calls.append(1)
        return real(c)

    monkeypatch.setattr(paper, "load_state", spy)
    _fake_gates(monkeypatch)
    assert _run(cfg).exit_code == 0
    assert len(calls) == 2  # einmal am Anfang, einmal vor dem Schreiben


def test_broken_desk_exit1(tmp_path):
    cfg = _cfg(tmp_path)
    nightly.desk_path(cfg).parent.mkdir(parents=True, exist_ok=True)
    nightly.desk_path(cfg).write_text("{kaputt", encoding="utf-8")
    res = _run(cfg)
    assert res.exit_code == 1 and "desk.json" in res.errors[0]


# ---------------------------------------------------------------- End-to-End (echte Gates)

@pytest.mark.parametrize("seed,g3_passes", [(7, True), (4, False)])
def test_end_to_end_real_gates(tmp_path, seed, g3_passes):
    cfg = _cfg(tmp_path, perm4=20)
    _write_desk(cfg, _entry(stage="match"))
    bars = _bars(days=365 + 70, seed=seed)
    res = _run(cfg, bars_provider=lambda st, c: bars)
    assert res.exit_code == 0, res.errors
    st = _desk(cfg)[SID]
    lr = st["last_recheck"]
    assert lr["status"] in ("bestanden", "durchgefallen")
    # gleiche Zahlen wie ein direkter Aufruf derselben Gate-Funktionen
    from strategy_desk.paper import _grid_template
    from strategy_desk import strategies
    from strategy_desk.split import split_dev_wf

    tpl, _ = _grid_template(strategies.get("tsmom"), st)
    split = split_dev_wf(bars, cfg.train_days, cfg.gates.wf_min_days)
    g3 = walkforward.gate3(bars, split, tpl, cfg)
    assert bool(g3.passed) is g3_passes  # beide Zweige (mit/ohne Gate 4) abgedeckt
    assert lr["g3"]["pf"] == pytest.approx(g3.metrics["pf"])
    assert lr["g3"]["total_return"] == pytest.approx(g3.metrics["total_return"])
    if g3.passed:
        g4 = gates.gate4(bars, split, tpl, cfg, real_value=g3.wf.value, progress=False)
        assert lr["g4"]["p_value"] == pytest.approx(g4.p_value)
        assert lr["passed"] is bool(g4.passed)
    else:
        assert lr["g4"] is None and lr["passed"] is False
    assert st["stage"] == ("match" if lr["passed"] else "lab")


# ---------------------------------------------------------------- CLI

def test_cli_strategy_id_with_comma_and_exit_codes(monkeypatch, tmp_path, capsys):
    sid = "BTC|ema_cross|fast=10,mult=1.5"
    cfg = _cfg(tmp_path)
    _write_desk(cfg, _entry(sid=sid, template="ema_cross", params={"fast": 10, "mult": 1.5},
                            axes={"fast": [8, 10], "mult": [1.5, 2.0]}))
    _fake_gates(monkeypatch, g3_pass=False)
    monkeypatch.setattr(paper, "_default_provider", lambda now_ms: _provider())
    small = ["--train-days", "365", "--set", "gates.wf_min_days=30", "--perm4", "20"]
    assert cli.main(["recheck", "--root", str(tmp_path), "--strategy", sid] + small) == 0
    out = capsys.readouterr().out
    out.encode("ascii")
    assert "paper -> lab" in out and "Exit-Code 0" in out
    assert _desk(cfg)[sid]["stage"] == "lab"
    assert cli.main(["recheck", "--root", str(tmp_path), "--strategy", "BTC|nix"] + small) == 1
    assert "unbekannte Strategie-ID" in capsys.readouterr().out


def test_cli_scheduler_and_help(monkeypatch, capsys):
    def boom(*a, **k):
        raise AssertionError("darf nicht rechnen")

    monkeypatch.setattr(recheck, "run_recheck", boom)
    assert "recheck" not in cli.PLACEHOLDERS
    assert cli.main(["recheck", "--scheduler"]) == 0
    text = capsys.readouterr().out
    text.encode("ascii")
    assert "/SC WEEKLY /D SUN /ST 20:00 /F" in text
    assert scheduler.recheck_cron_line(project_root()) in text
    assert cli.main(["recheck", "-h"]) == 0
    assert "OOS-Nutzungszaehler" in capsys.readouterr().out


# ---------------------------------------------------------------- Scheduler + Wrapper

def test_scheduler_commands():
    p = PureWindowsPath(r"C:\Users\Max Muster\strategy desk")
    create, run = scheduler.recheck_windows_commands(p)
    assert create == ('schtasks /Create /TN "StrategyDesk Recheck" '
                      r'/TR "\"C:\Users\Max Muster\strategy desk\run_recheck.bat\"" '
                      "/SC WEEKLY /D SUN /ST 20:00 /F")
    assert run == 'schtasks /Run /TN "StrategyDesk Recheck"'
    assert scheduler.recheck_cron_line("/home/me/my desk") == (
        "0 20 * * 0 cd '/home/me/my desk' && sh run_recheck.sh >/dev/null 2>&1")
    assert "100\\%" in scheduler.recheck_cron_line("/x/100%")
    text = scheduler.format_recheck_scheduler_help(Path("/home/me/my desk"))
    text.encode("ascii")
    assert "recheck_<YYYY-MM-DD>.log" in text and "a-Shell" in text


def test_wrapper_files():
    sh_raw, bat_raw = SH.read_bytes(), BAT.read_bytes()
    sh_raw.decode("ascii")
    bat_raw.decode("ascii")
    assert b"\r" not in sh_raw
    assert bat_raw.count(b"\n") == bat_raw.count(b"\r\n") > 0
    bat = bat_raw.decode("ascii")
    assert 'cd /d "%~dp0"' in bat and r"logs\recheck_" in bat and "STRATEGY_DESK_PYTHON" in bat
    assert "-m strategy_desk recheck %*" in bat and "2>&1" in bat
    assert re.search(r"exit /b %(RC|ERRORLEVEL)%", bat)


@pytest.mark.skipif(not HAVE_SH or os.name == "nt", reason="POSIX-sh noetig")
def test_sh_wrapper_logs_and_exit_code(tmp_path):
    assert subprocess.run(["sh", "-n", str(SH)]).returncode == 0
    proj = tmp_path / "mein desk"
    proj.mkdir()
    shutil.copy2(SH, proj / "run_recheck.sh")
    fake = tmp_path / "python"
    fake.write_text('#!/bin/sh\necho "FAKE args: $*"\nexit 1\n', encoding="ascii")
    fake.chmod(fake.stat().st_mode | stat.S_IXUSR)
    env = dict(os.environ, STRATEGY_DESK_PYTHON=str(fake))
    r = subprocess.run(["sh", str(proj / "run_recheck.sh"), "--strategy", "A|b|c=1"],
                       env=env, capture_output=True, text=True)
    assert r.returncode == 1 and "Exit-Code 1" in r.stdout
    logs = list((proj / "logs").glob("recheck_*.log"))
    assert len(logs) == 1 and re.fullmatch(r"recheck_\d{4}-\d{2}-\d{2}\.log", logs[0].name)
    log = logs[0].read_text(encoding="utf-8")
    assert "FAKE args: -m strategy_desk recheck --strategy A|b|c=1" in log
    assert "Exit-Code 1 =====" in log
