"""OOS-Nutzungszaehler gegen Multiple Testing (SPEC §13, §12).

Problem (SPEC §13 "viele Ideen auf demselben ungesehenen Jahr testen"): Jede Idee, die
Gate 3 erreicht, wird auf den Out-of-sample-Daten (Walk-forward-Bereich) bewertet. Wer
genug Ideen auf demselben OOS-Fenster ausprobiert, findet irgendwann eine, die nur durch
Zufall besteht - und benutzte OOS-Daten werden nie wieder "frisch" (SPEC §12). Dieses
Modul zaehlt deshalb dauerhaft mit, wie viele Ideen je OOS-Fenster schon bewertet wurden.

Datei: state/oos_usage.json (UTF-8, JSON-Objekt). Schluessel je OOS-Fenster:

    "<source>|<symbol>|<tf>|<wf_start_iso>|<wf_end_iso>"

(wf_start/wf_end = Oeffnungszeit der ersten / letzten Bar des Walk-forward-Bereichs aus
split.Split, ISO-8601 in UTC mit "Z", z. B. 2024-01-01T00:00:00Z). Wert:

    {"count": int, "templates": [...], "first_utc": "...", "last_utc": "..."}

- count: Anzahl Bewertungen auf genau diesem Fenster. Jede Idee (Symbol x Template), die
  Gate 3 erreicht, zaehlt +1 - auch wenn sie Gate 3 oder 4 nicht besteht, und auch, wenn
  dasselbe Template spaeter noch einmal laeuft (der Zaehler kann nicht wissen, ob sich
  dazwischen etwas geaendert hat; konservativ = jede Bewertung zaehlt).
- templates: Namen der bewerteten Templates (jeder Name einmal, Reihenfolge der ersten
  Bewertung). first_utc / last_utc: Zeitpunkt der ersten / letzten Bewertung.

Ueberlappende Fenster: Der exakte Schluessel aendert sich, sobald neue Bars dazukommen
(wf_end waechst mit jedem Nachladen). Damit der Zaehler nach einem Daten-Update nicht
scheinbar wieder bei 0 beginnt, meldet state_for() zusaetzlich die Summe ueber alle
gespeicherten Fenster mit gleicher Quelle und gleichem Symbol (Timeframe egal: gleiche
Marktdaten), deren Zeitraum sich mit dem aktuellen ueberschneidet (overlap_count).

Warnung (warning_lines): ab count > 1 "ACHTUNG Multiple Testing: auf diesem OOS-Fenster
wurden bereits N Ideen bewertet"; zusaetzlich, wenn ueberlappende Fenster mehr Bewertungen
ergeben, eine zweite Zeile mit der Gesamtzahl.

Robustheit (bewusste Entscheidung):
- Schreiben atomar: Inhalt in eine temporaere Datei im selben Ordner, flush + fsync, dann
  os.replace (alte oder neue Datei, nie eine halbe). Bei Fehlern wird die temporaere Datei
  entfernt und die alte Datei bleibt unveraendert.
- Kaputte Datei (kein gueltiges JSON/UTF-8 oder falscher Aufbau): klare Fehlermeldung
  (OOSUsageError, Unterklasse von net.DataError) mit Pfad und Abhilfe - die Datei wird
  NICHT ueberschrieben und NICHT automatisch zurueckgesetzt. Grund: Ein stiller Neustart
  bei 0 wuerde genau die Warnung unterdruecken, fuer die es den Zaehler gibt (eine
  erfundene, zu kleine Zahl, SPEC §0), und benutzte OOS-Daten waeren scheinbar wieder
  frisch (SPEC §12). Der Nutzer entscheidet selbst: Datei reparieren oder bewusst
  umbenennen/loeschen (setzt den Zaehler zurueck).
- Gleichzeitige Laeufe auf demselben state/-Ordner sind nicht gegeneinander gesperrt
  (lesen-aendern-schreiben je Idee dauert Millisekunden; im schlimmsten Fall geht eine
  Zaehlung verloren, die Datei bleibt aber gueltig).
"""
from __future__ import annotations

import json
import os
import tempfile
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd

from .net import DataError

__all__ = [
    "USAGE_FILENAME",
    "OOSUsageError",
    "UsageState",
    "usage_path",
    "window_key",
    "split_key",
    "parse_key",
    "load_usage",
    "save_usage",
    "record",
    "state_for",
    "lookup",
    "warning_lines",
    "format_state",
]

USAGE_FILENAME = "oos_usage.json"
_SEP = "|"


class OOSUsageError(DataError):
    """Zaehler-Datei unlesbar oder falsch aufgebaut (Datei bleibt unveraendert)."""


@dataclass
class UsageState:
    """Stand des Zaehlers fuer ein OOS-Fenster (nach den Bewertungen dieses Laufs).

    key: Schluessel (siehe Modul-Docstring); source/symbol/tf/wf_start/wf_end: seine
    Bestandteile; count: Bewertungen auf genau diesem Fenster; templates: bewertete
    Templates; first_utc/last_utc: erste/letzte Bewertung ("" wenn noch keine);
    overlap_count: Bewertungen auf allen ueberlappenden Fenstern gleicher Quelle und
    gleichen Symbols (inklusive dieses Fensters); overlap_windows: Anzahl dieser Fenster
    (mit count > 0); path: Datei des Zaehlers.
    """

    key: str
    source: str
    symbol: str
    tf: str
    wf_start: str
    wf_end: str
    count: int = 0
    templates: List[str] = field(default_factory=list)
    first_utc: str = ""
    last_utc: str = ""
    overlap_count: int = 0
    overlap_windows: int = 0
    path: Optional[Path] = None


# ---------------------------------------------------------------------------
# Schluessel
# ---------------------------------------------------------------------------
def usage_path(cfg_or_dir: Any) -> Path:
    """Pfad der Zaehler-Datei: <state>/oos_usage.json (Config oder state-Ordner)."""
    paths = getattr(cfg_or_dir, "paths", None)
    if paths is not None:
        return Path(paths.state) / USAGE_FILENAME
    return Path(cfg_or_dir) / USAGE_FILENAME


def _utc_iso(ts: Any) -> str:
    """Zeitpunkt als ISO-8601 in UTC mit "Z" (ohne Zeitzone = UTC angenommen)."""
    t = pd.Timestamp(ts)
    if t is pd.NaT or pd.isna(t):
        raise ValueError("OOS-Zaehler: ungueltiger Zeitpunkt %r" % (ts,))
    t = t.tz_localize("UTC") if t.tzinfo is None else t.tz_convert("UTC")
    return t.strftime("%Y-%m-%dT%H:%M:%SZ")


def _clean(part: Any, what: str) -> str:
    text = str(part).strip()
    if not text:
        raise ValueError("OOS-Zaehler: %s darf nicht leer sein" % what)
    return text.replace(_SEP, "_")


def window_key(source: str, symbol: str, tf: str, wf_start: Any, wf_end: Any) -> str:
    """Schluessel "<source>|<symbol>|<tf>|<wf_start_iso>|<wf_end_iso>" eines OOS-Fensters."""
    return _SEP.join([
        _clean(source, "source"), _clean(symbol, "symbol"), _clean(tf, "tf"),
        _utc_iso(wf_start), _utc_iso(wf_end),
    ])


def split_key(bars: Any, split: Any) -> str:
    """Schluessel fuer Bars (source, symbol, tf) und deren Datenaufteilung (split.Split)."""
    return window_key(bars.source, bars.symbol, bars.tf, split.wf_start_time, split.wf_end_time)


def parse_key(key: str) -> Optional[Tuple[str, str, str, pd.Timestamp, pd.Timestamp]]:
    """(source, symbol, tf, wf_start, wf_end) oder None, wenn der Schluessel nicht passt."""
    parts = str(key).split(_SEP)
    if len(parts) != 5:
        return None
    try:
        start = pd.Timestamp(parts[3])
        end = pd.Timestamp(parts[4])
    except (TypeError, ValueError):
        return None
    if pd.isna(start) or pd.isna(end):
        return None
    start = start.tz_localize("UTC") if start.tzinfo is None else start.tz_convert("UTC")
    end = end.tz_localize("UTC") if end.tzinfo is None else end.tz_convert("UTC")
    return parts[0], parts[1], parts[2], start, end


# ---------------------------------------------------------------------------
# Datei
# ---------------------------------------------------------------------------
def _broken(path: Path, detail: str) -> OOSUsageError:
    return OOSUsageError(
        "OOS-Zaehler %s ist beschaedigt (%s) - Datei wurde NICHT veraendert. Bitte reparieren "
        "oder bewusst umbenennen/loeschen (das setzt den Multiple-Testing-Zaehler zurueck; "
        "benutzte OOS-Daten werden dadurch nicht wieder frisch)." % (path, detail))


def _validate(data: Any, path: Path) -> Dict[str, Dict[str, Any]]:
    if not isinstance(data, dict):
        raise _broken(path, "JSON-Objekt erwartet, gefunden %s" % type(data).__name__)
    out: Dict[str, Dict[str, Any]] = {}
    for key, entry in data.items():
        if not isinstance(entry, dict):
            raise _broken(path, "Eintrag %r ist kein Objekt" % key)
        count = entry.get("count")
        if isinstance(count, bool) or not isinstance(count, int) or count < 0:
            raise _broken(path, "Eintrag %r: count muss eine ganze Zahl >= 0 sein, nicht %r" % (key, count))
        templates = entry.get("templates", [])
        if not isinstance(templates, list) or not all(isinstance(t, str) for t in templates):
            raise _broken(path, "Eintrag %r: templates muss eine Liste von Namen sein" % key)
        for name in ("first_utc", "last_utc"):
            if not isinstance(entry.get(name, ""), str):
                raise _broken(path, "Eintrag %r: %s muss ein Text sein" % (key, name))
        out[str(key)] = dict(entry)
    return out


def load_usage(path: Any) -> Dict[str, Dict[str, Any]]:
    """Zaehler-Datei lesen: fehlt sie -> {} (noch nichts bewertet).

    Unlesbar, kein UTF-8/JSON oder falscher Aufbau -> OOSUsageError (Datei unveraendert).
    """
    p = Path(path)
    try:
        raw = p.read_bytes()
    except FileNotFoundError:
        return {}
    except OSError as exc:
        raise OOSUsageError("OOS-Zaehler %s nicht lesbar: %s" % (p, exc)) from None
    try:
        data = json.loads(raw.decode("utf-8"))
    except UnicodeDecodeError as exc:
        raise _broken(p, "kein UTF-8: %s" % exc) from None
    except ValueError as exc:
        raise _broken(p, "kein gueltiges JSON: %s" % exc) from None
    return _validate(data, p)


def save_usage(path: Any, data: Dict[str, Dict[str, Any]]) -> None:
    """Atomar schreiben (temporaere Datei im selben Ordner + os.replace), UTF-8."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(data, indent=2, sort_keys=True, ensure_ascii=False) + "\n"
    fd, tmp = tempfile.mkstemp(prefix=p.name + ".", suffix=".tmp", dir=str(p.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, str(p))
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def _now_utc() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


# ---------------------------------------------------------------------------
# Zaehlen und Abfragen
# ---------------------------------------------------------------------------
def state_for(data: Dict[str, Dict[str, Any]], key: str, path: Optional[Path] = None) -> UsageState:
    """Stand fuer key aus bereits geladenen Daten (inkl. ueberlappender Fenster)."""
    parsed = parse_key(key)
    if parsed is None:
        raise ValueError("OOS-Zaehler: ungueltiger Schluessel %r" % (key,))
    src, sym, tf, start, end = parsed
    entry = data.get(key) or {}
    overlap_count = 0
    overlap_windows = 0
    for other, e in data.items():
        o = parse_key(other)
        if o is None or o[0] != src or o[1] != sym:
            continue
        cnt = int(e.get("count", 0))
        if cnt > 0 and o[3] <= end and start <= o[4]:
            overlap_count += cnt
            overlap_windows += 1
    parts = key.split(_SEP)
    return UsageState(
        key=key, source=src, symbol=sym, tf=tf, wf_start=parts[3], wf_end=parts[4],
        count=int(entry.get("count", 0)), templates=list(entry.get("templates", [])),
        first_utc=str(entry.get("first_utc", "")), last_utc=str(entry.get("last_utc", "")),
        overlap_count=overlap_count, overlap_windows=overlap_windows, path=path,
    )


def lookup(path: Any, key: str) -> UsageState:
    """Stand fuer key aus der Datei lesen (ohne zu zaehlen)."""
    p = Path(path)
    return state_for(load_usage(p), key, p)


def record(path: Any, key: str, template: str, now_utc: Optional[str] = None) -> UsageState:
    """Eine Bewertung auf dem OOS-Fenster key zaehlen (+1) und atomar speichern.

    template: Name der bewerteten Idee (wird in templates aufgenommen, falls neu).
    now_utc: Zeitstempel (Standard: jetzt, ISO in UTC). Rueckgabe: neuer Stand.
    Kaputte Datei oder Schreibfehler -> OOSUsageError (die alte Datei bleibt unveraendert).
    """
    if parse_key(key) is None:
        raise ValueError("OOS-Zaehler: ungueltiger Schluessel %r" % (key,))
    p = Path(path)
    data = load_usage(p)
    now = now_utc or _now_utc()
    entry = dict(data.get(key) or {})
    entry["count"] = int(entry.get("count", 0)) + 1
    templates = list(entry.get("templates", []))
    name = str(template)
    if name not in templates:
        templates.append(name)
    entry["templates"] = templates
    entry["first_utc"] = entry.get("first_utc") or now
    entry["last_utc"] = now
    data[key] = entry
    try:
        save_usage(p, data)
    except OSError as exc:
        raise OOSUsageError("OOS-Zaehler %s konnte nicht gespeichert werden (alte Datei unveraendert): %s"
                            % (p, exc)) from None
    return state_for(data, key, p)


# ---------------------------------------------------------------------------
# Ausgabe (ASCII)
# ---------------------------------------------------------------------------
def warning_lines(state: Optional[UsageState], label: str = "") -> List[str]:
    """Multiple-Testing-Warnungen: ab count > 1 und bei mehr Bewertungen auf ueberlappenden Fenstern.

    label: optionaler Zusatz hinter "ACHTUNG Multiple Testing" (z. B. Symbol in der
    Zusammenfassung). Keine Warnung -> leere Liste.
    """
    if state is None:
        return []
    head = "ACHTUNG Multiple Testing%s: " % ((" (%s)" % label) if label else "")
    out: List[str] = []
    if state.count > 1:
        out.append(head + "auf diesem OOS-Fenster wurden bereits %d Ideen bewertet" % state.count)
    if state.overlap_count > 1 and state.overlap_count > state.count:
        out.append(head + "auf ueberlappenden OOS-Fenstern (%s %s, %d Fenster) wurden insgesamt %d Ideen "
                   "bewertet" % (state.source, state.symbol, state.overlap_windows, state.overlap_count))
    return out


def format_state(state: UsageState) -> str:
    """Eine Zeile: Fenster, Anzahl Bewertungen, Templates, erste Bewertung."""
    tpl = ", ".join(state.templates) if state.templates else "-"
    text = "%s %s %s, OOS %s .. %s: %d Idee(n) bewertet (%s)" % (
        state.source, state.symbol, state.tf, state.wf_start, state.wf_end, state.count, tpl)
    if state.first_utc:
        text += ", erste Bewertung %s" % state.first_utc
    return text
