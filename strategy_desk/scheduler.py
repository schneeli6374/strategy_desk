"""Scheduler-Hilfe fuer den Nachtlauf (SPEC 8).

Erzeugt nur TEXT: die schtasks-Befehle fuer den Windows Task Scheduler, eine
cron-Zeile und eine Hilfeseite inkl. Hinweisen fuer a-Shell (iPad). Es wird
hier NIE schtasks oder crontab ausgefuehrt - der Nutzer kopiert die Befehle
selbst. Pfade mit Leerzeichen werden korrekt gequotet.
"""
from __future__ import annotations

import re
from pathlib import Path, PurePath
from typing import List, Tuple, Union

TASK_NAME = "StrategyDesk Nightly"
DEFAULT_TIME = "21:00"

PathLike = Union[str, PurePath]


def _parse_time(time: str) -> Tuple[int, int]:
    """Prueft "HH:MM" (24h) und liefert (Stunde, Minute); sonst ValueError."""
    m = re.fullmatch(r"(\d{1,2}):(\d{2})", str(time).strip())
    if not m or int(m.group(1)) > 23 or int(m.group(2)) > 59:
        raise ValueError(f"Uhrzeit '{time}' ungueltig - erwartet HH:MM (z. B. 21:00)")
    return int(m.group(1)), int(m.group(2))


def _as_path(project_dir: PathLike) -> PurePath:
    """Strings werden zu Path; PurePath-Objekte (z. B. PureWindowsPath) bleiben."""
    return project_dir if isinstance(project_dir, PurePath) else Path(project_dir)


def windows_commands(project_dir: PathLike, time: str = DEFAULT_TIME) -> List[str]:
    """schtasks-Befehle (cmd.exe): Aufgabe taeglich anlegen (/F = ueberschreiben)
    und einmal sofort zum Testen starten. Der Pfad zur .bat steht in \\"...\\",
    damit Leerzeichen im Pfad funktionieren."""
    h, m = _parse_time(time)
    bat = _as_path(project_dir) / "run_nightly.bat"
    tr = '"\\"' + str(bat) + '\\""'
    return [
        f'schtasks /Create /TN "{TASK_NAME}" /TR {tr} /SC DAILY /ST {h:02d}:{m:02d} /F',
        f'schtasks /Run /TN "{TASK_NAME}"',
    ]


def _sh_quote(text: str) -> str:
    """Immer in einfache Anfuehrungszeichen setzen (POSIX-sh); ' wird zu '\\''."""
    return "'" + text.replace("'", "'\\''") + "'"


def cron_line(project_dir: PathLike, time: str = DEFAULT_TIME) -> str:
    """crontab-Zeile fuer den taeglichen Nachtlauf. % ist in crontab ein
    Sonderzeichen (Zeilenumbruch) und wird deshalb als \\% maskiert."""
    h, m = _parse_time(time)
    quoted = _sh_quote(str(_as_path(project_dir))).replace("%", "\\%")
    return f"{m} {h} * * * cd {quoted} && sh run_nightly.sh >/dev/null 2>&1"


def format_scheduler_help(project_dir: PathLike, time: str = DEFAULT_TIME) -> str:
    """Hilfeseite (ASCII-Text, abgesehen vom Pfad selbst) mit beiden Varianten
    und Hinweisen zu Ruhezustand, a-Shell und Logdateien."""
    root = _as_path(project_dir)
    win = windows_commands(root, time)
    cron = cron_line(root, time)
    ashell = f"cd {_sh_quote(str(root))} && sh run_nightly.sh"
    logs = root / "logs"
    lines = [
        f"Nachtlauf planen (SPEC 8) - taeglich {time} Uhr",
        "=" * 50,
        "Hinweis: Dieser Befehl fuehrt nichts aus - Befehle selbst kopieren.",
        "Lange Gate-4-Laeufe vor dem Schlafen starten; Rechner muss dann laufen.",
        "",
        "1) Windows (Task Scheduler), in cmd.exe ausfuehren:",
        f"   {win[0]}",
        "   Sofort testen:",
        f"   {win[1]}",
        f'   Entfernen: schtasks /Delete /TN "{TASK_NAME}" /F',
        "   - Der PC muss an sein und darf nicht im Ruhezustand/Energiesparmodus sein",
        "     (Aufgabenplanung -> Aufgabe -> Bedingungen: 'Computer zum Ausfuehren",
        "     reaktivieren' optional). Standard: laeuft nur, wenn du angemeldet bist.",
        "   - Anderer Python: Umgebungsvariable STRATEGY_DESK_PYTHON auf python.exe setzen.",
        "",
        "2) Linux/macOS (cron), mit 'crontab -e' diese Zeile eintragen:",
        f"   {cron}",
        "   - cron hat einen kurzen PATH: ggf. STRATEGY_DESK_PYTHON=/pfad/zu/python3",
        "     vor 'sh run_nightly.sh' setzen.",
        "",
        "3) iPad (a-Shell): a-Shell hat kein cron.",
        "   In der iOS-App 'Kurzbefehle' eine Automation 'Tageszeit' anlegen und als",
        "   Aktion den a-Shell-Kurzbefehl (Execute Command) mit diesem Befehl nutzen:",
        f"   {ashell}",
        "   - iPad muss entsperrt bzw. a-Shell aktiv sein; lange Laeufe besser am PC.",
        "",
        f"Logs: {logs / 'nightly_<YYYY-MM-DD>.log'}",
        "      (stdout+stderr, Kopf/Fuss mit Zeitstempel, Exit-Code).",
    ]
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Paper-Tick (Phase 7a): stuendlich
# ---------------------------------------------------------------------------
PAPER_TASK_NAME = "StrategyDesk PaperTick"
PAPER_CRON_MINUTE = 5  # 5 Minuten nach voller Stunde: Kerzen sind dann sicher geschlossen


def paper_windows_commands(project_dir: PathLike) -> List[str]:
    """schtasks-Befehle (cmd.exe) fuer den stuendlichen Paper-Tick: Aufgabe anlegen
    (/SC HOURLY, /F = ueberschreiben) und einmal sofort starten. Pfad in \\"...\\"."""
    bat = _as_path(project_dir) / "run_paper_tick.bat"
    tr = '"\\"' + str(bat) + '\\""'
    return [
        f'schtasks /Create /TN "{PAPER_TASK_NAME}" /TR {tr} /SC HOURLY /F',
        f'schtasks /Run /TN "{PAPER_TASK_NAME}"',
    ]


def paper_cron_line(project_dir: PathLike) -> str:
    """crontab-Zeile: stuendlich um hh:05 (% wird als \\% maskiert)."""
    quoted = _sh_quote(str(_as_path(project_dir))).replace("%", "\\%")
    return f"{PAPER_CRON_MINUTE} * * * * cd {quoted} && sh run_paper_tick.sh >/dev/null 2>&1"


def format_paper_scheduler_help(project_dir: PathLike) -> str:
    """Hilfeseite (ASCII, abgesehen vom Pfad) fuer den stuendlichen Paper-Tick."""
    root = _as_path(project_dir)
    win = paper_windows_commands(root)
    cron = paper_cron_line(root)
    ashell = f"cd {_sh_quote(str(root))} && sh run_paper_tick.sh"
    logs = root / "logs"
    lines = [
        "Paper-Tick planen (SPEC 9) - stuendlich",
        "=" * 50,
        "Hinweis: Dieser Befehl fuehrt nichts aus - Befehle selbst kopieren.",
        "paper-tick ist idempotent: jede geschlossene Bar wird genau einmal gebucht.",
        "Stuendlich (oder oefter/seltener) ist daher unkritisch; verpasste Laeufe",
        "(PC aus, Ruhezustand) holt der naechste Tick nach.",
        "Kill-Schalter: existiert state/KILL, bucht paper-tick nichts (Exit-Code 0).",
        "",
        "1) Windows (Task Scheduler), in cmd.exe ausfuehren:",
        f"   {win[0]}",
        "   Sofort testen:",
        f"   {win[1]}",
        f'   Entfernen: schtasks /Delete /TN "{PAPER_TASK_NAME}" /F',
        "   - Laeuft nur, wenn der PC an ist (Standard: nur bei Anmeldung).",
        "   - Anderer Python: Umgebungsvariable STRATEGY_DESK_PYTHON auf python.exe setzen.",
        "",
        "2) Linux/macOS (cron), mit 'crontab -e' diese Zeile eintragen:",
        f"   {cron}",
        "   - cron hat einen kurzen PATH: ggf. STRATEGY_DESK_PYTHON=/pfad/zu/python3",
        "     vor 'sh run_paper_tick.sh' setzen.",
        "",
        "3) iPad (a-Shell): a-Shell hat kein cron.",
        "   In der iOS-App 'Kurzbefehle' eine Automation (z. B. mehrmals taeglich) mit dem",
        "   a-Shell-Kurzbefehl (Execute Command) und diesem Befehl anlegen:",
        f"   {ashell}",
        "",
        f"Logs: {logs / 'paper_tick_<YYYY-MM-DD>.log'}",
        "      (stdout+stderr, Kopf/Fuss mit Zeitstempel, Exit-Code).",
    ]
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Re-Check (Phase 7b): woechentlich, Sonntag 20:00
# ---------------------------------------------------------------------------
RECHECK_TASK_NAME = "StrategyDesk Recheck"
RECHECK_TIME = "20:00"


def recheck_windows_commands(project_dir: PathLike) -> List[str]:
    """schtasks-Befehle (cmd.exe) fuer den woechentlichen Re-Check: Aufgabe anlegen
    (/SC WEEKLY /D SUN /ST 20:00, /F = ueberschreiben) und einmal sofort starten."""
    bat = _as_path(project_dir) / "run_recheck.bat"
    tr = '"\\"' + str(bat) + '\\""'
    return [
        f'schtasks /Create /TN "{RECHECK_TASK_NAME}" /TR {tr} /SC WEEKLY /D SUN /ST {RECHECK_TIME} /F',
        f'schtasks /Run /TN "{RECHECK_TASK_NAME}"',
    ]


def recheck_cron_line(project_dir: PathLike) -> str:
    """crontab-Zeile: sonntags 20:00 (% wird als \\% maskiert)."""
    quoted = _sh_quote(str(_as_path(project_dir))).replace("%", "\\%")
    return f"0 20 * * 0 cd {quoted} && sh run_recheck.sh >/dev/null 2>&1"


def format_recheck_scheduler_help(project_dir: PathLike) -> str:
    """Hilfeseite (ASCII, abgesehen vom Pfad) fuer den woechentlichen Re-Check."""
    root = _as_path(project_dir)
    win = recheck_windows_commands(root)
    cron = recheck_cron_line(root)
    ashell = f"cd {_sh_quote(str(root))} && sh run_recheck.sh"
    logs = root / "logs"
    lines = [
        f"Re-Check planen (SPEC 9) - woechentlich sonntags {RECHECK_TIME} Uhr",
        "=" * 50,
        "Hinweis: Dieser Befehl fuehrt nichts aus - Befehle selbst kopieren.",
        "recheck rechnet Gate 3 + Gate 4 fuer alle aktiven Strategien neu (Gate 4 ist",
        "langsam) und stuft bei Durchfall oder Drift-Kill ins Labor zurueck - nie nach oben.",
        "",
        "1) Windows (Task Scheduler), in cmd.exe ausfuehren:",
        f"   {win[0]}",
        "   Sofort testen:",
        f"   {win[1]}",
        f'   Entfernen: schtasks /Delete /TN "{RECHECK_TASK_NAME}" /F',
        "   - Der PC muss an sein und darf nicht im Ruhezustand sein (Standard: nur bei Anmeldung).",
        "   - Anderer Python: Umgebungsvariable STRATEGY_DESK_PYTHON auf python.exe setzen.",
        "",
        "2) Linux/macOS (cron), mit 'crontab -e' diese Zeile eintragen:",
        f"   {cron}",
        "   - cron hat einen kurzen PATH: ggf. STRATEGY_DESK_PYTHON=/pfad/zu/python3",
        "     vor 'sh run_recheck.sh' setzen.",
        "",
        "3) iPad (a-Shell): a-Shell hat kein cron.",
        "   In der iOS-App 'Kurzbefehle' eine woechentliche Automation mit dem",
        "   a-Shell-Kurzbefehl (Execute Command) und diesem Befehl anlegen:",
        f"   {ashell}",
        "   - lange Gate-4-Laeufe besser am PC.",
        "",
        f"Logs: {logs / 'recheck_<YYYY-MM-DD>.log'}",
        "      (stdout+stderr, Kopf/Fuss mit Zeitstempel, Exit-Code).",
    ]
    return "\n".join(lines)
