"""Tests fuer den Befehl paper-tick (CLI), die Paper-Tick-Wrapper und die stuendliche
Scheduler-Hilfe (Phase 7a).

paper.run_tick wird fuer die reinen CLI-Tests durch ein Fake-Modul ersetzt; die Tests mit
der echten Paper-Engine (ohne desk.json, KILL) laufen nur, wenn strategy_desk/paper.py
existiert. Der .sh-Wrapper laeuft echt mit einem Fake-Python, die .bat nur als Text.
Kein Netz.
"""
from __future__ import annotations

import os
import re
import shutil
import stat
import subprocess
import sys
import types
from pathlib import Path, PureWindowsPath

import pytest

import strategy_desk
from strategy_desk import cli, scheduler
from strategy_desk.config import project_root

ROOT = Path(__file__).resolve().parents[1]
SH = ROOT / "run_paper_tick.sh"
BAT = ROOT / "run_paper_tick.bat"
HAVE_SH = shutil.which("sh") is not None
HAVE_PAPER = (ROOT / "strategy_desk" / "paper.py").is_file()


# ---------------------------------------------------------------- Fake paper.py

def _install_fake_paper(monkeypatch, exit_code=0, calls=None, raise_on_call=False):
    fake = types.ModuleType("strategy_desk.paper")

    def run_tick(cfg, *, bars_provider=None, now=None, log=None, alarm=None):
        if raise_on_call:
            raise AssertionError("run_tick darf hier nicht aufgerufen werden")
        if calls is not None:
            calls.append(cfg)
        if log is not None:
            log("fake log zeile")
        if alarm is not None:
            alarm("!!! DRIFT-KILL X: fake")
        return types.SimpleNamespace(exit_code=exit_code, kill=False)

    fake.run_tick = run_tick
    fake.format_tick = lambda res: "FAKE-ZUSAMMENFASSUNG exit=%d" % res.exit_code
    monkeypatch.setitem(sys.modules, "strategy_desk.paper", fake)
    monkeypatch.setattr(strategy_desk, "paper", fake, raising=False)
    return fake


def test_paper_tick_no_longer_placeholder():
    assert "paper-tick" not in cli.PLACEHOLDERS
    for n in ("kill", "unkill"):  # seit Phase 7b umgesetzt (tests/test_promote.py)
        assert n not in cli.PLACEHOLDERS


@pytest.mark.parametrize("code,expected", [(0, 0), (1, 1)])
def test_cli_calls_run_tick_and_passes_exit_code(monkeypatch, capsys, tmp_path, code, expected):
    calls = []
    _install_fake_paper(monkeypatch, exit_code=code, calls=calls)
    assert cli.main(["paper-tick", "--root", str(tmp_path)]) == expected
    cap = capsys.readouterr()
    assert len(calls) == 1 and Path(calls[0].paths.root) == tmp_path
    assert "fake log zeile" in cap.out
    assert "FAKE-ZUSAMMENFASSUNG exit=%d" % code in cap.out
    assert "!!! DRIFT-KILL X: fake" in cap.err  # Alarme auf stderr
    cap.out.encode("ascii")


def test_cli_scheduler_prints_hourly_commands_without_tick(monkeypatch, capsys):
    _install_fake_paper(monkeypatch, raise_on_call=True)
    assert cli.main(["paper-tick", "--scheduler"]) == 0
    text = capsys.readouterr().out
    text.encode("ascii")
    assert "/SC HOURLY" in text and "StrategyDesk PaperTick" in text
    assert str(project_root() / "run_paper_tick.bat") in text
    assert scheduler.paper_cron_line(project_root()) in text
    assert "idempotent" in text


def test_cli_help_has_example_and_notes(capsys):
    assert cli.main(["paper-tick", "-h"]) == 0
    text = capsys.readouterr().out
    text.encode("ascii")
    assert "python -m strategy_desk paper-tick" in text
    assert "--scheduler" in text
    for word in ("Idempotent", "stuendlich", "KILL", "state/KILL", "nur Paper", "Exit-Code 0"):
        assert word in text, word
    assert "kommt in Phase" not in text


# ---------------------------------------------------------------- echte Paper-Engine

def _snapshot(root: Path):
    return {
        str(p.relative_to(root)): (p.read_bytes() if p.is_file() else None)
        for p in sorted(root.rglob("*"))
    }


@pytest.mark.skipif(not HAVE_PAPER, reason="strategy_desk/paper.py fehlt noch")
def test_real_tick_without_desk_json(capsys, tmp_path):
    assert cli.main(["paper-tick", "--root", str(tmp_path)]) == 0
    cap = capsys.readouterr()
    text = cap.out + cap.err
    text.encode("ascii")
    assert "keine aktiven strategien" in text.lower()
    assert "FEHLER" not in text


@pytest.mark.skipif(not HAVE_PAPER, reason="strategy_desk/paper.py fehlt noch")
def test_real_tick_kill_changes_nothing(capsys, tmp_path):
    state = tmp_path / "state"
    (state / "paper").mkdir(parents=True)
    (state / "KILL").write_text("manuell\n", encoding="utf-8")
    (state / "desk.json").write_text('{"schema": 1, "strategies": {}}\n', encoding="utf-8")
    (state / "paper" / "portfolio.json").write_text('{"schema": 1}\n', encoding="utf-8")
    before = _snapshot(tmp_path)
    assert cli.main(["paper-tick", "--root", str(tmp_path)]) == 0
    cap = capsys.readouterr()
    text = cap.out + cap.err
    text.encode("ascii")
    assert "KILL aktiv (state/KILL)" in text and "nichts gebucht" in text
    assert _snapshot(tmp_path) == before


# ---------------------------------------------------------------- Scheduler-Funktionen

def test_paper_windows_commands_quote_spaces():
    p = PureWindowsPath(r"C:\Users\Max Muster\strategy desk")
    create, run = scheduler.paper_windows_commands(p)
    assert create == (
        'schtasks /Create /TN "StrategyDesk PaperTick" '
        r'/TR "\"C:\Users\Max Muster\strategy desk\run_paper_tick.bat\"" '
        "/SC HOURLY /F"
    )
    assert run == 'schtasks /Run /TN "StrategyDesk PaperTick"'


def test_paper_cron_line_quotes():
    assert scheduler.paper_cron_line("/home/me/my desk") == (
        "5 * * * * cd '/home/me/my desk' && sh run_paper_tick.sh >/dev/null 2>&1"
    )
    assert scheduler.paper_cron_line("/x/it's 100%").startswith("5 * * * * cd '/x/it'\\''s 100\\%' && ")


def test_paper_help_ascii_and_nightly_unchanged():
    text = scheduler.format_paper_scheduler_help(Path("/home/me/my desk"))
    text.encode("ascii")
    assert "stuendlich" in text and "unkritisch" in text and "idempotent" in text
    assert scheduler.paper_cron_line(Path("/home/me/my desk")) in text
    assert "a-Shell" in text and "sh run_paper_tick.sh" in text
    assert "paper_tick_<YYYY-MM-DD>.log" in text and "state/KILL" in text
    # bestehende Nightly-Funktionen unveraendert
    assert scheduler.cron_line("/d") == "0 21 * * * cd '/d' && sh run_nightly.sh >/dev/null 2>&1"


# ---------------------------------------------------------------- Wrapper

def test_wrapper_files_line_endings_ascii():
    assert SH.is_file() and BAT.is_file()
    sh_raw, bat_raw = SH.read_bytes(), BAT.read_bytes()
    assert b"\r" not in sh_raw
    assert bat_raw.count(b"\n") == bat_raw.count(b"\r\n") > 0
    sh_raw.decode("ascii")
    bat_raw.decode("ascii")
    if os.name != "nt":
        assert SH.stat().st_mode & stat.S_IXUSR


@pytest.mark.skipif(not HAVE_SH, reason="sh nicht verfuegbar")
def test_sh_posix_syntax():
    r = subprocess.run(["sh", "-n", str(SH)], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    code = "\n".join(l for l in SH.read_text(encoding="ascii").splitlines()
                     if not l.lstrip().startswith("#"))
    for bashism in ("[[", "pipefail", "| tee", "function ", "declare ", "local "):
        assert bashism not in code, bashism
    assert "set -u" in code and "STRATEGY_DESK_PYTHON" in code and '"$@"' in code


@pytest.mark.skipif(not HAVE_SH or os.name == "nt", reason="POSIX-sh noetig")
def test_sh_run_logs_and_passes_exit_code(tmp_path):
    proj = tmp_path / "mein desk"
    proj.mkdir()
    shutil.copy2(SH, proj / "run_paper_tick.sh")
    fake_dir = tmp_path / "fake py"
    fake_dir.mkdir()
    fake = fake_dir / "python"
    fake.write_text(
        "#!/bin/sh\n"
        'echo "FAKE-OUT args: $*"\n'
        'echo "FAKE-ERR pwd: $(pwd)" >&2\n'
        "exit 4\n",
        encoding="ascii",
    )
    fake.chmod(fake.stat().st_mode | stat.S_IXUSR)
    env = dict(os.environ, STRATEGY_DESK_PYTHON=str(fake))
    r = subprocess.run(["sh", str(proj / "run_paper_tick.sh"), "--root", "x y"],
                       cwd=str(tmp_path), env=env, capture_output=True, text=True)
    assert r.returncode == 4, (r.stdout, r.stderr)
    assert "Paper-Tick beendet (Exit-Code 4)" in r.stdout
    logs = list((proj / "logs").glob("paper_tick_*.log"))
    assert len(logs) == 1
    assert re.fullmatch(r"paper_tick_\d{4}-\d{2}-\d{2}\.log", logs[0].name)
    log = logs[0].read_text(encoding="utf-8")
    assert "FAKE-OUT args: -m strategy_desk paper-tick --root x y" in log
    assert "FAKE-ERR pwd: " + str(proj.resolve()) in log
    assert re.search(r"===== ENDE  \d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2} \| Exit-Code 4", log)
    fake.write_text("#!/bin/sh\nexit 0\n", encoding="ascii")  # Erfolg wird auch durchgereicht
    r = subprocess.run(["sh", str(proj / "run_paper_tick.sh")], env=env, capture_output=True, text=True)
    assert r.returncode == 0
    assert logs[0].read_text(encoding="utf-8").count("===== START") == 2


def test_bat_text():
    text = BAT.read_text(encoding="ascii")
    assert 'cd /d "%~dp0"' in text
    assert r"logs\paper_tick_" in text and "mkdir" in text
    assert "STRATEGY_DESK_PYTHON" in text
    assert "-m strategy_desk paper-tick %*" in text
    assert "2>&1" in text and "%ERRORLEVEL%" in text
    assert re.search(r"exit /b %(RC|ERRORLEVEL)%", text)
    assert "nightly" not in text
