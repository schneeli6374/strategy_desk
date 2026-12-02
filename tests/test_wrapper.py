"""Tests fuer die Nachtlauf-Wrapper (run_nightly.sh/.bat) und scheduler.py (SPEC 8).

Der .sh-Wrapper wird echt mit sh ausgefuehrt, aber mit einem Fake-Python
(STRATEGY_DESK_PYTHON), das nur Ausgabe schreibt und mit Code 3 endet.
Die .bat wird nur als Text geprueft (kein Windows verfuegbar).
"""
from __future__ import annotations

import os
import re
import shutil
import stat
import subprocess
from pathlib import Path, PureWindowsPath

import pytest

from strategy_desk import scheduler

ROOT = Path(__file__).resolve().parents[1]
SH = ROOT / "run_nightly.sh"
BAT = ROOT / "run_nightly.bat"
HAVE_SH = shutil.which("sh") is not None


def test_scripts_exist_and_gitattributes():
    assert SH.is_file() and BAT.is_file()
    attrs = (ROOT / ".gitattributes").read_text(encoding="utf-8")
    assert re.search(r"^\*\.bat\s+text\s+eol=crlf", attrs, re.M)
    assert re.search(r"^\*\.sh\s+text\s+eol=lf", attrs, re.M)


def test_line_endings_and_ascii():
    sh_raw = SH.read_bytes()
    bat_raw = BAT.read_bytes()
    assert b"\r" not in sh_raw
    assert bat_raw.count(b"\n") == bat_raw.count(b"\r\n") > 0
    sh_raw.decode("ascii")
    bat_raw.decode("ascii")


@pytest.mark.skipif(not HAVE_SH, reason="sh nicht verfuegbar")
def test_sh_posix_syntax():
    r = subprocess.run(["sh", "-n", str(SH)], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    text = SH.read_text(encoding="ascii")
    code = "\n".join(l for l in text.splitlines() if not l.lstrip().startswith("#"))
    for bashism in ("[[", "pipefail", "| tee", "function ", "declare ", "local "):
        assert bashism not in code, bashism
    assert "set -u" in code
    assert "STRATEGY_DESK_PYTHON" in code
    assert '"$@"' in code


@pytest.mark.skipif(not HAVE_SH or os.name == "nt", reason="POSIX-sh noetig")
def test_sh_run_logs_and_passes_exit_code(tmp_path):
    proj = tmp_path / "mein desk"          # Leerzeichen im Projektpfad
    proj.mkdir()
    shutil.copy2(SH, proj / "run_nightly.sh")
    fake_dir = tmp_path / "fake py"         # Leerzeichen im Python-Pfad
    fake_dir.mkdir()
    fake = fake_dir / "python"
    fake.write_text(
        "#!/bin/sh\n"
        'echo "FAKE-OUT args: $*"\n'
        'echo "FAKE-ERR pwd: $(pwd)" >&2\n'
        "exit 3\n",
        encoding="ascii",
    )
    fake.chmod(fake.stat().st_mode | stat.S_IXUSR)
    env = dict(os.environ, STRATEGY_DESK_PYTHON=str(fake))
    r = subprocess.run(
        ["sh", str(proj / "run_nightly.sh"), "--symbols", "BTC", "ETH", "--tf", "4h"],
        cwd=str(tmp_path), env=env, capture_output=True, text=True,
    )
    assert r.returncode == 3, (r.stdout, r.stderr)
    assert "Exit-Code 3" in r.stdout
    logs = list((proj / "logs").glob("nightly_*.log"))
    assert len(logs) == 1
    assert re.fullmatch(r"nightly_\d{4}-\d{2}-\d{2}\.log", logs[0].name)
    log = logs[0].read_text(encoding="utf-8")
    assert "FAKE-OUT args: -m strategy_desk nightly --symbols BTC ETH --tf 4h" in log
    assert "FAKE-ERR pwd: " + str(proj.resolve()) in log   # stderr + Skriptverzeichnis
    stamp = r"\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}"
    assert re.search(r"===== START " + stamp, log)
    assert re.search(r"===== ENDE  " + stamp + r" \| Exit-Code 3", log)
    # zweiter Lauf am selben Tag haengt an (nicht ueberschreiben)
    subprocess.run(["sh", str(proj / "run_nightly.sh")], env=env, capture_output=True)
    assert logs[0].read_text(encoding="utf-8").count("===== START") == 2


def test_bat_text():
    text = BAT.read_text(encoding="ascii")
    assert 'cd /d "%~dp0"' in text
    assert "mkdir" in text and "logs" in text
    assert r"logs\nightly_" in text
    assert "STRATEGY_DESK_PYTHON" in text
    assert "-m strategy_desk nightly %*" in text
    assert "2>&1" in text
    assert "%ERRORLEVEL%" in text
    assert re.search(r"exit /b %(RC|ERRORLEVEL)%", text)


def test_windows_commands_quote_spaces():
    p = PureWindowsPath(r"C:\Users\Max Muster\strategy desk")
    create, run = scheduler.windows_commands(p)
    assert create == (
        'schtasks /Create /TN "StrategyDesk Nightly" '
        r'/TR "\"C:\Users\Max Muster\strategy desk\run_nightly.bat\"" '
        "/SC DAILY /ST 21:00 /F"
    )
    assert run == 'schtasks /Run /TN "StrategyDesk Nightly"'
    assert "/ST 06:30" in scheduler.windows_commands(p, "6:30")[0]
    with pytest.raises(ValueError):
        scheduler.windows_commands(p, "25:00")


def test_cron_line_quotes():
    assert scheduler.cron_line("/home/me/my desk") == (
        "0 21 * * * cd '/home/me/my desk' && sh run_nightly.sh >/dev/null 2>&1"
    )
    line = scheduler.cron_line("/x/it's 100%", "05:07")
    assert line.startswith("7 5 * * * cd '/x/it'\\''s 100\\%' && ")


def test_format_help_ascii_and_complete():
    text = scheduler.format_scheduler_help(Path("/home/me/my desk"))
    text.encode("ascii")
    assert "schtasks /Create" in text and "/F" in text and "21:00" in text
    assert scheduler.cron_line(Path("/home/me/my desk")) in text
    assert "Ruhezustand" in text
    assert "a-Shell" in text and "Kurzbefehle" in text and "sh run_nightly.sh" in text
    assert "nightly_<YYYY-MM-DD>.log" in text
