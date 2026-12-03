"""Paper-Engine (Befehl paper-tick, SPEC 9): bar-close-getriebenes Paper-Trading.

NUR Paper: echte Order-Ausfuehrung ist nicht Teil dieses Projekts (SPEC 0/9); live.py wird
hier nie importiert. Auch Strategien der Stufen match/live_small/full werden nur als Paper
gebucht.

Ablauf eines Ticks (run_tick), mehrfach taeglich aufrufbar und idempotent:
  1. KILL: existiert state/KILL, bricht der Tick SOFORT ab - nichts wird geladen oder
     geschrieben, Exit-Code 0. Nach Entfernen der Datei holt der naechste Tick die
     verpassten Bars nach (wie nach einem ausgeschalteten PC).
  2. desk.json laden. AKTIV = Stufe paper/match/live_small/full. Ledger mit Status
     "stopped" (Drift-Kill) werden nicht mehr gebucht. Ein Ledger mit offener Position,
     dessen Strategie nicht (mehr) aktiv ist (Stufe lab/retired oder Eintrag fehlt), wird
     nur noch glattgestellt (Ziel 0 an der naechsten Bar), damit keine Position haengt.
  3. Alle Ledger in state/paper/ laden (die Portfolio-Equity braucht ALLE). Kaputte Datei
     -> DataError, Exit 1, nichts geschrieben, nie still ueberschrieben.
  4. Bars je Strategie laden (bars_provider, Standard data.load_bars mit Quelle/tf des
     Eintrags); Fehler je Strategie isoliert (Fehlermeldung, die anderen laufen weiter).
     Nur Bars mit T_close = T_open + tf <= jetzt zaehlen.
  5. Neuer Ledger: KEIN Rueckwaertshandel. last_close_utc = letzte geschlossene Bar,
     sofort neu optimieren, gehandelt wird erst ab der naechsten Bar.
  6. Alle neuen Bars (T_close > last_close_utc des jeweiligen Ledgers) auf EINER Zeitachse
     nach T_close, gleiche Zeit in sortierter ID-Reihenfolge. Je Zeitpunkt T:
       a) Mark-to-Market: offene Position verdient qty*(close_T - close_prev) (bleibt
          unrealisiert, entry_price-basiert); Funding = side*|qty|*close_prev*f wird
          sofort realisiert (Long zahlt, Short erhaelt).
       b) Tagesverlust (risk.day_step, UTC-Tag nach T_close): Sperre -> alle offenen
          Positionen aller Strategien zum jeweils letzten bekannten Close schliessen (mit
          Kosten), flat bis zum ersten T mit neuem UTC-Datum.
       c) je Strategie: Re-Optimierung falls faellig, dann Signal: Zielposition = pos[t]
          des Templates (kausal, volle geladene Serie) bzw. 0 bei Sperre/Glattstellen.
          Wechsel: alte Position zum Close schliessen (cost_per_side*|qty|*close), neue
          eroeffnen, wenn weniger als max_open_positions offen sind (ueber ALLE
          Strategien); Groesse risk.position_notional(aktuelle Portfolio-Equity),
          qty = side*notional/close, Kosten cost_per_side*notional.
       d) Einheits-Return fuer den Drift-Kill: r[t-1] = drift.unit_return_step(...) mit
          der TATSAECHLICHEN Paper-Position (gleiche Formel wie engine.unit_returns).
  7. Drift-Kill je aktive Strategie (drift.check) nach allen Bars: Position zum letzten
     Close schliessen, Ledger "stopped", desk.json paper_stopped + history (Stufe bleibt),
     deutlicher Alarm auf stderr.
  8. KILL erneut pruefen (auch vor jeder einzelnen Datei), dann schreiben: alle
     geaenderten Ledger, danach portfolio.json, ggf. desk.json. Jede Datei atomar
     (temp-Datei im selben Ordner + fsync + os.replace) und nur, wenn sich ihr Inhalt
     aendert. Jeder Ledger hat sein eigenes last_close_utc: ein wiederholter Tick nach
     einem Teilabsturz bucht keine Bar doppelt.

Re-Optimierung: beim Anlegen und sobald T_close >= last_reopt_close_utc + reopt_days Tage:
sweep.sweep (Plateau-Mitte, wie die Gates) auf einem NEUEN Bars-Objekt mit den Bars
T_open >= T_close - reopt_lookback_days und Index <= t (kausal, eigener Indikator-Cache).
Gitter: idea.axes aus desk.json (Teil-Gitter), sonst das volle Template-Gitter. Weniger als
reopt_min_days Historie -> Parameter bleiben (Ereignis); auch dann laeuft die 30-Tage-Frist
neu an (sonst gaebe es an jeder Bar einen neuen Versuch).

Buchhaltung (Invarianten, siehe Tests):
  Portfolio-Equity = capital + Summe(realized_pnl) + Summe(qty*(last_price - entry_price))
  ueber ALLE Ledger - wird nie gespeichert, immer aus den Ledgern berechnet.
  realized_pnl = Summe(Trade-pnl) - (fees + funding der offenen Position);
  Trade-pnl = qty*(exit - entry) - fees(Ein+Aus) - funding.
  fees_paid = Summe(Trade-fees) + fees der offenen Position (funding_paid analog, signiert:
  negativ = erhalten).

Ledger-Felder zusaetzlich zum Vertrag (noetig fuer Equity und Einheits-Returns ohne
erneutes Rechnen): last_price (Close der zuletzt verarbeiteten Bar), last_pos/prev_pos
(tatsaechliche Paper-Position der letzten/vorletzten Bar, -1/0/+1), entry_blocked
(null/"limit"/"equity": Einstieg blockiert - das Ereignis wird nur einmal geloggt),
position.reason_entry, stop.close_utc. unit_returns-Eintraege tragen die close_utc der Bar t,
zu der r[t] gehoert (Index wie engine.unit_returns); bekannt wird r[t] erst mit Bar t+1.
"""
from __future__ import annotations

import copy
import dataclasses
import hashlib
import json
import math
import os
import re
import sys
import tempfile
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Tuple

import numpy as np
import pandas as pd

from . import drift, risk, strategies
from . import sweep as _sweep
from .config import tf_ms
from .data import Bars
from .net import DataError
from .nightly import base_template, desk_path, load_desk, save_desk

__all__ = [
    "ACTIVE_STAGES",
    "KILL_TEXT",
    "LEDGER_SCHEMA",
    "PORTFOLIO_SCHEMA",
    "TickResult",
    "format_tick",
    "ledger_filename",
    "ledger_path",
    "load_ledger",
    "load_portfolio",
    "paper_dir",
    "portfolio_equity",
    "portfolio_path",
    "run_tick",
    "save_ledger",
    "save_portfolio",
    "unrealized_pnl",
]

LEDGER_SCHEMA = 1
PORTFOLIO_SCHEMA = 1
PAPER_DIRNAME = "paper"
PORTFOLIO_FILENAME = "portfolio.json"
ACTIVE_STAGES = ("paper", "match", "live_small", "full")
STATUS_ACTIVE = "active"
STATUS_STOPPED = "stopped"
DAY_MS = 86_400_000
KILL_TEXT = "KILL aktiv (state/KILL) - paper-tick gestoppt, nichts gebucht"
KILL_HINT = ("Nach Entfernen der Datei holt der naechste paper-tick die verpassten Bars nach "
             "(wie nach einem ausgeschalteten PC).")
_EPOCH = datetime(1970, 1, 1, tzinfo=timezone.utc)
_ISO_FMT = "%Y-%m-%dT%H:%M:%SZ"
_HINT = "Datei pruefen/reparieren (sie wird nicht automatisch ueberschrieben)"
_SAFE_RE = re.compile(r"[^A-Za-z0-9._-]")
_TAG_RE = re.compile(r"[A-Za-z0-9_.-]+")

BarsProvider = Callable[[Mapping[str, Any], Any], Any]
LogFn = Callable[[str], None]


# ---------------------------------------------------------------------------
# Kleine Hilfen
# ---------------------------------------------------------------------------
def _ascii(text: Any) -> str:
    s = str(text)
    if s.isascii():
        return s
    from .cli import to_ascii

    return to_ascii(s)


def _iso(ms: int) -> str:
    return (_EPOCH + timedelta(milliseconds=int(ms))).strftime(_ISO_FMT)


def _dt(ms: int) -> datetime:
    return _EPOCH + timedelta(milliseconds=int(ms))


def _ms(dt: datetime) -> int:
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return int((dt.astimezone(timezone.utc) - _EPOCH) // timedelta(milliseconds=1))


def _parse_iso(value: Any, what: str) -> int:
    if not isinstance(value, str):
        raise DataError("%s: Zeit als Text erwartet, nicht %r" % (what, value))
    try:
        dt = datetime.strptime(value, _ISO_FMT)
    except ValueError:
        raise DataError("%s: ungueltige Zeit %r (erwartet YYYY-MM-DDTHH:MM:SSZ)" % (what, value)) from None
    return _ms(dt.replace(tzinfo=timezone.utc))


def _fmt_v(v: Any) -> str:
    if isinstance(v, bool):
        return str(v)
    if isinstance(v, int):
        return str(v)
    if isinstance(v, float):
        return str(int(v)) if v.is_integer() else "%g" % v
    return str(v)


def _fmt_params(p: Mapping[str, Any]) -> str:
    return " ".join("%s=%s" % (k, _fmt_v(v)) for k, v in p.items()) if p else "(keine Parameter)"


def _price(x: float) -> str:
    return "%.10g" % float(x)


def _side_txt(s: int) -> str:
    return {1: "+1 long", -1: "-1 short"}.get(int(s), "0 flat")


def _is_num(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v))


def _dump(obj: Any) -> str:
    return json.dumps(obj, indent=1, ensure_ascii=False, allow_nan=False) + "\n"


def _atomic_write(path: Path, text: str) -> None:
    """Atomar schreiben: temp-Datei im selben Ordner + flush + fsync + os.replace (UTF-8).

    Bricht das Schreiben ab, bleibt die alte Datei unveraendert (temp-Datei wird entfernt).
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, str(path))
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def _same_text(path: Path, text: str) -> bool:
    try:
        return path.is_file() and path.read_text(encoding="utf-8") == text
    except (OSError, UnicodeDecodeError):
        return False


def _default_alarm(text: str) -> None:
    sys.stderr.write(_ascii(text) + "\n")
    sys.stderr.flush()


# ---------------------------------------------------------------------------
# Pfade, Ledger, Portfolio
# ---------------------------------------------------------------------------
def paper_dir(cfg: Any) -> Path:
    """Ordner der Paper-Dateien: state/paper/."""
    return Path(cfg.paths.state) / PAPER_DIRNAME


def ledger_filename(sid: str) -> str:
    """Sicherer, eindeutiger Dateiname aus der Strategie-ID.

    Nur [A-Za-z0-9._-] (Rest -> '_'), hoechstens 80 Zeichen, plus immer ein Hash-Suffix
    (sha1 der ID), damit verschiedene IDs nie dieselbe Datei ergeben (z. B. 'a|b' / 'a_b')
    und nie portfolio.json getroffen wird.
    """
    sid = str(sid)
    safe = _SAFE_RE.sub("_", sid)[:80]
    if not safe or safe.startswith("."):
        safe = "_" + safe
    digest = hashlib.sha1(sid.encode("utf-8")).hexdigest()[:10]
    return "%s-%s.json" % (safe, digest)


def ledger_path(cfg: Any, sid: str) -> Path:
    return paper_dir(cfg) / ledger_filename(sid)


def portfolio_path(cfg: Any) -> Path:
    return paper_dir(cfg) / PORTFOLIO_FILENAME


def _bad(path: Path, msg: str) -> DataError:
    return DataError("%s: %s - %s" % (path, msg, _HINT))


def _check_ledger(d: Any, path: Path) -> Dict[str, Any]:
    """Prueft einen geladenen Ledger; Fehler -> DataError (nie still reparieren)."""
    if not isinstance(d, dict):
        raise _bad(path, "Ledger ist kein JSON-Objekt")
    if d.get("schema") != LEDGER_SCHEMA or isinstance(d.get("schema"), bool):
        raise _bad(path, "unbekanntes Ledger-schema %r (unterstuetzt: %d)" % (d.get("schema"), LEDGER_SCHEMA))
    sid = d.get("id")
    if not isinstance(sid, str) or not sid:
        raise _bad(path, "Ledger ohne gueltige id")
    for k in ("symbol", "template", "tf"):
        if not isinstance(d.get(k), str) or not d.get(k):
            raise _bad(path, "Feld %s fehlt/ungueltig" % k)
    try:
        tf_ms(d["tf"])
    except ValueError as exc:
        raise _bad(path, str(exc)) from None
    if d.get("status") not in (STATUS_ACTIVE, STATUS_STOPPED):
        raise _bad(path, "status muss 'active' oder 'stopped' sein, nicht %r" % (d.get("status"),))
    for k in ("realized_pnl", "fees_paid", "funding_paid"):
        if not _is_num(d.get(k)):
            raise _bad(path, "Feld %s ist keine endliche Zahl: %r" % (k, d.get(k)))
    for k in ("reopt_history", "trades", "events", "unit_returns"):
        if not isinstance(d.get(k), list):
            raise _bad(path, "Feld %s muss eine Liste sein" % k)
    if not isinstance(d.get("params"), dict):
        raise _bad(path, "Feld params muss ein Objekt sein")
    for k in ("last_close_utc", "started_close_utc", "last_reopt_close_utc", "params_since_close_utc"):
        if k not in d:
            raise _bad(path, "Feld %s fehlt" % k)
        if d[k] is not None:
            _parse_iso(d[k], "%s: %s" % (path, k))
    lp = d.get("last_price")
    if lp is not None and not (_is_num(lp) and lp > 0):
        raise _bad(path, "last_price muss eine Zahl > 0 oder null sein, nicht %r" % (lp,))
    if d["last_close_utc"] is not None and lp is None:
        raise _bad(path, "last_price fehlt zu last_close_utc")
    for k in ("last_pos", "prev_pos"):
        v = d.get(k)
        if isinstance(v, bool) or v not in (-1, 0, 1):
            raise _bad(path, "Feld %s muss -1, 0 oder 1 sein, nicht %r" % (k, v))
    if d.get("entry_blocked") not in (None, "limit", "equity"):
        raise _bad(path, "entry_blocked ungueltig: %r" % (d.get("entry_blocked"),))
    for i, u in enumerate(d["unit_returns"]):
        if not isinstance(u, dict) or not _is_num(u.get("r")) or not isinstance(u.get("close_utc"), str):
            raise _bad(path, "unit_returns[%d] ungueltig: %r" % (i, u))
    pos = d.get("position")
    if pos is not None:
        if not isinstance(pos, dict):
            raise _bad(path, "position muss ein Objekt oder null sein")
        side = pos.get("side")
        if isinstance(side, bool) or side not in (1, -1):
            raise _bad(path, "position.side muss 1 oder -1 sein, nicht %r" % (side,))
        for k in ("qty", "entry_price", "notional", "fees", "funding"):
            if not _is_num(pos.get(k)):
                raise _bad(path, "position.%s ist keine endliche Zahl: %r" % (k, pos.get(k)))
        if pos["qty"] == 0 or (pos["qty"] > 0) != (side > 0):
            raise _bad(path, "position.qty %r passt nicht zu side %r" % (pos["qty"], side))
        if pos["entry_price"] <= 0:
            raise _bad(path, "position.entry_price muss > 0 sein")
        _parse_iso(pos.get("entry_close_utc"), "%s: position.entry_close_utc" % path)
        if lp is None:
            raise _bad(path, "offene Position ohne last_price")
    return d


def _read_json(path: Path, what: str) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise DataError("%s unlesbar (%s: %s): %s - %s" % (what, type(exc).__name__, exc, path, _HINT))


def load_ledger(cfg: Any, sid: str) -> Optional[Dict[str, Any]]:
    """Ledger einer Strategie lesen; fehlt -> None; kaputt/fremde ID -> DataError."""
    path = ledger_path(cfg, sid)
    if not path.exists():
        return None
    led = _check_ledger(_read_json(path, "Ledger"), path)
    if led["id"] != sid:
        raise _bad(path, "Ledger gehoert zu %r, nicht zu %r" % (led["id"], sid))
    return led


def save_ledger(cfg: Any, ledger: Mapping[str, Any]) -> Path:
    """Ledger atomar nach state/paper/<sicherer Name>.json schreiben."""
    path = ledger_path(cfg, str(ledger["id"]))
    _atomic_write(path, _dump(dict(ledger)))
    return path


def _load_all_ledgers(cfg: Any) -> Dict[str, Dict[str, Any]]:
    """Alle Ledger in state/paper/ (ausser portfolio.json); Datei muss zur ID passen."""
    pdir = paper_dir(cfg)
    out: Dict[str, Dict[str, Any]] = {}
    if not pdir.is_dir():
        return out
    for path in sorted(pdir.glob("*.json")):
        if path.name == PORTFOLIO_FILENAME:
            continue
        led = _check_ledger(_read_json(path, "Ledger"), path)
        if path.name != ledger_filename(led["id"]):
            raise _bad(path, "Ledger der ID %r muesste %s heissen (nicht automatisch umbenannt)"
                       % (led["id"], ledger_filename(led["id"])))
        out[led["id"]] = led
    return out


def load_portfolio(cfg: Any) -> Optional[Dict[str, Any]]:
    """portfolio.json lesen; fehlt -> None; kaputt -> DataError."""
    path = portfolio_path(cfg)
    if not path.exists():
        return None
    d = _read_json(path, "portfolio.json")
    if not isinstance(d, dict):
        raise _bad(path, "portfolio.json ist kein JSON-Objekt")
    if d.get("schema") != PORTFOLIO_SCHEMA or isinstance(d.get("schema"), bool):
        raise _bad(path, "unbekanntes schema %r (unterstuetzt: %d)" % (d.get("schema"), PORTFOLIO_SCHEMA))
    cap = d.get("capital")
    if not _is_num(cap) or cap <= 0:
        raise _bad(path, "capital muss eine Zahl > 0 sein, nicht %r" % (cap,))
    if d.get("last_tick_utc") is not None:
        _parse_iso(d["last_tick_utc"], "%s: last_tick_utc" % path)
    if d.get("day") is not None:
        risk.DayState.from_dict(d["day"])
    if not isinstance(d.get("kill_seen", False), bool):
        raise _bad(path, "kill_seen muss true/false sein")
    return d


def save_portfolio(cfg: Any, pf: Mapping[str, Any]) -> Path:
    """portfolio.json atomar schreiben."""
    path = portfolio_path(cfg)
    _atomic_write(path, _dump(dict(pf)))
    return path


def unrealized_pnl(ledger: Mapping[str, Any], price: Optional[float] = None) -> float:
    """Unrealisierte Preis-PnL der offenen Position: qty * (Preis - entry_price).

    price None -> last_price des Ledgers (Close der zuletzt verarbeiteten Bar). Flat -> 0.
    Offene Position ohne bekannten Preis -> DataError (nie Zahlen erfinden).
    """
    pos = ledger.get("position")
    if not pos:
        return 0.0
    p = ledger.get("last_price") if price is None else price
    if p is None:
        raise DataError("Ledger %s: offene Position ohne bekannten Close" % ledger.get("id"))
    return float(pos["qty"]) * (float(p) - float(pos["entry_price"]))


def portfolio_equity(ledgers: Any, last_closes: Optional[Mapping[str, float]], capital: float) -> float:
    """Portfolio-Equity = capital + Summe(realized_pnl) + Summe(unrealisierte PnL).

    ledgers: Liste oder dict ID -> Ledger (ALLE Ledger, auch gestoppte). last_closes:
    ID -> letzter bekannter Close (fehlt/None -> last_price des Ledgers). Summiert in
    sortierter ID-Reihenfolge (deterministisch).
    """
    items: Iterable[Mapping[str, Any]] = ledgers.values() if isinstance(ledgers, Mapping) else ledgers
    closes = last_closes or {}
    total = float(capital)
    for led in sorted(items, key=lambda x: str(x["id"])):
        total += float(led["realized_pnl"])
        total += unrealized_pnl(led, closes.get(led["id"]))
    return total


def _count_open(ledgers: Mapping[str, Mapping[str, Any]]) -> int:
    return sum(1 for led in ledgers.values() if led.get("position"))


# ---------------------------------------------------------------------------
# Ergebnis
# ---------------------------------------------------------------------------
@dataclass
class TickResult:
    """Ergebnis eines paper-tick (exit_code: 0 ok inkl. KILL, 1 bei Fehlern)."""

    now_utc: str = ""
    processed_bars: int = 0
    trades_opened: int = 0
    trades_closed: int = 0
    events: List[str] = field(default_factory=list)
    stopped: List[str] = field(default_factory=list)
    locked: bool = False
    equity: Optional[float] = None
    errors: List[str] = field(default_factory=list)
    kill: bool = False
    exit_code: int = 0
    changed_files: List[Path] = field(default_factory=list)
    strategies: List[Dict[str, Any]] = field(default_factory=list)
    notes: List[str] = field(default_factory=list)
    capital: Optional[float] = None
    open_positions: int = 0
    max_open_positions: int = 0
    day: Optional[Dict[str, Any]] = None
    day_limit: Optional[float] = None
    active: int = 0


class _Work:
    """Arbeitszustand einer Strategie waehrend eines Ticks (nicht gespeichert)."""

    def __init__(self, sid: str, st: Dict[str, Any], mode: str, stage: Optional[str]):
        self.sid = sid
        self.st = st
        self.mode = mode            # "active" oder "closing" (nur glattstellen)
        self.stage = stage
        self.ledger: Optional[Dict[str, Any]] = None
        self.bars: Any = None
        self.close: Optional[np.ndarray] = None
        self.topen: Optional[np.ndarray] = None
        self.tclose: Optional[np.ndarray] = None
        self.new_idx: List[int] = []
        self.tpl: Any = None
        self.grid_tpl: Any = None
        self.grid_desc = ""
        self.pos: Optional[np.ndarray] = None
        self.pending: Optional[Tuple[float, float, int, int, str]] = None
        self.n_new = 0
        self.opened = 0
        self.closed = 0
        self.reopt: List[str] = []
        self.created = False
        self.error: Optional[str] = None


def _event(led: Dict[str, Any], close_utc: str, typ: str, text: str, res: Optional[TickResult]) -> None:
    text = _ascii(text)
    led["events"].append({"close_utc": close_utc, "type": typ, "text": text})
    if res is not None:
        res.events.append("[%s] %s: %s" % (close_utc, _ascii(led["id"]), text))


# ---------------------------------------------------------------------------
# Buchungen
# ---------------------------------------------------------------------------
def _side(led: Mapping[str, Any]) -> int:
    pos = led.get("position")
    return int(pos["side"]) if pos else 0


def _close_position(led: Dict[str, Any], price: float, close_utc: str, reason: str, cps: float) -> Dict[str, Any]:
    """Offene Position zum Preis schliessen: Kosten cps*|qty|*Preis, PnL realisieren, Trade loggen."""
    pos = led["position"]
    qty = float(pos["qty"])
    price = float(price)
    fee = float(cps) * abs(qty) * price
    gross = qty * (price - float(pos["entry_price"]))
    led["realized_pnl"] = float(led["realized_pnl"]) + gross - fee
    led["fees_paid"] = float(led["fees_paid"]) + fee
    fees = float(pos["fees"]) + fee
    funding = float(pos["funding"])
    trade = {
        "entry_close_utc": pos["entry_close_utc"],
        "exit_close_utc": close_utc,
        "side": int(pos["side"]),
        "entry_price": float(pos["entry_price"]),
        "exit_price": price,
        "qty": qty,
        "pnl": gross - fees - funding,
        "fees": fees,
        "funding": funding,
        "reason_entry": str(pos.get("reason_entry", "")),
        "reason_exit": _ascii(reason),
    }
    led["trades"].append(trade)
    led["position"] = None
    return trade


def _open_position(led: Dict[str, Any], side: int, price: float, close_utc: str, notional: float,
                   reason: str, cps: float) -> None:
    """Neue Position zum Close eroeffnen; Kosten cps*notional sofort realisiert."""
    price = float(price)
    notional = float(notional)
    fee = float(cps) * notional
    led["realized_pnl"] = float(led["realized_pnl"]) - fee
    led["fees_paid"] = float(led["fees_paid"]) + fee
    led["position"] = {
        "side": int(side),
        "qty": int(side) * notional / price,
        "entry_price": price,
        "entry_close_utc": close_utc,
        "notional": notional,
        "fees": fee,
        "funding": 0.0,
        "reason_entry": _ascii(reason),
    }


def _new_ledger(sid: str, st: Mapping[str, Any], tpl: Any, params: Dict[str, Any], bars: Any,
                t_close_ms: int, price: float, tf: str) -> Dict[str, Any]:
    t_iso = _iso(t_close_ms)
    return {
        "schema": LEDGER_SCHEMA,
        "id": sid,
        "symbol": str(st.get("symbol") or bars.symbol),
        "template": tpl.name,
        "tf": tf,
        "source": str(st.get("source") or bars.source),
        "status": STATUS_ACTIVE,
        "stop": None,
        "params": dict(params),
        "params_since_close_utc": t_iso,
        "last_reopt_close_utc": None,
        "reopt_history": [],
        "started_close_utc": None,
        "last_close_utc": t_iso,
        "last_price": float(price),
        "last_pos": 0,
        "prev_pos": 0,
        "entry_blocked": None,
        "position": None,
        "realized_pnl": 0.0,
        "fees_paid": 0.0,
        "funding_paid": 0.0,
        "trades": [],
        "events": [],
        "unit_returns": [],
    }


# ---------------------------------------------------------------------------
# Daten und Templates
# ---------------------------------------------------------------------------
def _bar_times(bars: Any, tf: str) -> Tuple[np.ndarray, np.ndarray]:
    """(T_open, T_close) in UTC-Millisekunden."""
    idx = pd.DatetimeIndex(bars.df.index)
    idx = idx.tz_localize("UTC") if idx.tz is None else idx.tz_convert("UTC")
    open_ms = np.asarray((idx - pd.Timestamp(0, tz="UTC")) // pd.Timedelta(milliseconds=1), dtype=np.int64)
    return open_ms, open_ms + np.int64(tf_ms(tf))


def _default_provider(now_ms: int) -> BarsProvider:
    def provider(st: Mapping[str, Any], cfg: Any) -> Any:
        from .data import load_bars

        c = copy.deepcopy(cfg)
        if st.get("source"):
            c.data.source = str(st["source"])
        if st.get("tf"):
            c.data.tf = str(st["tf"])
        # Cache immer als abgelaufen behandeln -> inkrementell ab der letzten Kerze nachladen;
        # sonst saehe ein stuendlicher Tick bis zu cache_hours (12 h) lang keine neuen Bars.
        c.data.cache_hours = 0.0
        return load_bars(str(st["symbol"]), c, now_ms=now_ms)

    return provider


def _grid_template(tpl: Any, st: Mapping[str, Any]) -> Tuple[Any, str]:
    """Sweep-Gitter: idea.axes aus desk.json als Teil-Gitter (wie ideas.idea_template), sonst voll."""
    idea = st.get("idea")
    axes = idea.get("axes") if isinstance(idea, Mapping) else None
    if not isinstance(axes, Mapping) or not axes:
        return tpl, "volles Gitter"
    iid = idea.get("id")
    tag = iid if isinstance(iid, str) and _TAG_RE.fullmatch(iid) else "paper"
    try:
        new_axes = {k: (tuple(axes[k]) if k in axes else tpl.axes[k]) for k in tpl.axes}
        defaults = {k: v[len(v) // 2] for k, v in new_axes.items()}
        g = dataclasses.replace(tpl, name="%s@%s" % (tpl.name, tag), axes=new_axes, defaults=defaults)
    except (TypeError, ValueError) as exc:
        return tpl, "volles Gitter (idea.axes ungueltig: %s)" % _ascii(exc)
    desc = " ".join("%s=%s" % (k, ",".join(_fmt_v(x) for x in v)) for k, v in g.axes.items())
    return g, "Teil-Gitter %s" % desc


def _label(led: Mapping[str, Any]) -> str:
    return "%s %s" % (led["template"], _fmt_params(led["params"]))


# ---------------------------------------------------------------------------
# Schritte eines Zeitpunkts
# ---------------------------------------------------------------------------
def _reopt_due(led: Mapping[str, Any], t_ms: int, pc: Any) -> bool:
    last = led.get("last_reopt_close_utc")
    if last is None:
        return True
    return t_ms >= _parse_iso(last, "last_reopt_close_utc") + int(pc.reopt_days) * DAY_MS


def _reoptimize(cfg: Any, w: _Work, led: Dict[str, Any], i: int, res: TickResult) -> None:
    """Re-Optimierung an Bar i: Plateau-Mitte auf den Bars bis einschliesslich i (kausal)."""
    pc = cfg.paper
    t_ms = int(w.tclose[i])
    t_iso = _iso(t_ms)
    led["last_reopt_close_utc"] = t_iso
    old = dict(led["params"])
    i0 = int(np.searchsorted(w.topen, t_ms - int(pc.reopt_lookback_days) * DAY_MS, side="left"))
    i0 = min(i0, i)
    days = (t_ms - int(w.topen[i0])) / DAY_MS
    if days < pc.reopt_min_days:
        txt = ("Re-Optimierung uebersprungen: nur %d Tage Historie (mindestens %d) - Parameter bleiben %s"
               % (int(days), int(pc.reopt_min_days), _fmt_params(old)))
        _event(led, t_iso, "reopt_skipped", txt, res)
        w.reopt.append(txt)
        return
    window = Bars(w.bars.df.iloc[i0:i + 1], w.bars.symbol, w.bars.tf, w.bars.source, {"notice": "paper-reopt"})
    try:
        sr = _sweep.sweep(window, w.grid_tpl, cfg.engine, cfg.sweep)
        new = w.tpl.check_params(sr.chosen_params)
        pos = w.tpl.position_fn(w.bars, new) if new != old else None
    except (DataError, ValueError) as exc:
        txt = "Re-Optimierung fehlgeschlagen (%s) - Parameter bleiben %s" % (_ascii(exc), _fmt_params(old))
        _event(led, t_iso, "reopt_failed", txt, res)
        w.reopt.append(txt)
        return
    reasons = [_ascii(r) for r in (getattr(sr, "reasons", None) or [])]
    ok = bool(getattr(sr, "plateau_ok", False))
    led["reopt_history"].append({"close_utc": t_iso, "old": old, "new": dict(new), "plateau_ok": ok,
                                 "reasons": reasons})
    if new != old:
        led["params"] = dict(new)
        led["params_since_close_utc"] = t_iso
        w.pos = pos
    txt = "Re-Optimierung (%s, %d Bars / %d Tage bis %s): %s -> %s%s, Plateau %s%s" % (
        w.grid_desc, i + 1 - i0, int(days), t_iso, _fmt_params(old), _fmt_params(new),
        "" if new != old else " (unveraendert)", "ok" if ok else "NICHT ok",
        (" (" + "; ".join(reasons) + ")") if reasons else "")
    _event(led, t_iso, "reopt", txt, res)
    w.reopt.append(txt)


def _mark(cfg: Any, w: _Work, i: int) -> None:
    """Schritt 1: Mark-to-Market und Funding der offenen Position zur Bar i."""
    led = w.ledger
    c = float(w.close[i])
    t_iso = _iso(int(w.tclose[i]))
    c_prev = float(led["last_price"])
    w.pending = (c_prev, c, int(led["last_pos"]), int(led["prev_pos"]), led["last_close_utc"])
    pos = led["position"]
    if pos is not None:
        f = float(cfg.engine.funding_per_bar(led["tf"]))
        funding = int(pos["side"]) * abs(float(pos["qty"])) * c_prev * f
        led["realized_pnl"] = float(led["realized_pnl"]) - funding
        led["funding_paid"] = float(led["funding_paid"]) + funding
        pos["funding"] = float(pos["funding"]) + funding
    led["last_price"] = c
    led["last_close_utc"] = t_iso
    if led["started_close_utc"] is None:
        led["started_close_utc"] = t_iso
    w.n_new += 1


def _day_lock(cfg: Any, t_ms: int, day: Any, ledgers: Dict[str, Dict[str, Any]],
              works: Dict[str, _Work], res: TickResult) -> None:
    """Schritt 2 (Sperre neu): alle offenen Positionen aller Strategien schliessen."""
    t_iso = _iso(t_ms)
    reason = _ascii(day.lock_reason or "Tagesverlust-Grenze erreicht")
    cps = cfg.engine.cost_per_side
    closed = set()
    for sid in sorted(ledgers):
        led = ledgers[sid]
        if not led.get("position"):
            continue
        side = _side(led)
        price = float(led["last_price"])
        _close_position(led, price, led["last_close_utc"],
                        "Tagesverlust-Sperre bei %s: %s - Position %s zum letzten bekannten Close %s (Bar %s) "
                        "geschlossen" % (t_iso, reason, _side_txt(side), _price(price), led["last_close_utc"]), cps)
        led["last_pos"] = 0  # ab dem letzten Close effektiv flat
        res.trades_closed += 1
        if sid in works:
            works[sid].closed += 1
        closed.add(sid)
        _event(led, t_iso, "day_lock", "Tagesverlust-Sperre: %s; Position %s @ %s geschlossen, flat bis zum "
               "naechsten UTC-Tag" % (reason, _side_txt(side), _price(price)), res)
    for sid in sorted(works):
        w = works[sid]
        if w.ledger is not None and w.error is None and sid not in closed:
            _event(w.ledger, t_iso, "day_lock", "Tagesverlust-Sperre: %s; keine offene Position, kein Einstieg bis "
                   "zum naechsten UTC-Tag" % reason, res)


def _signal(cfg: Any, w: _Work, i: int, ledgers: Dict[str, Dict[str, Any]], day: Any, capital: float,
            res: TickResult) -> None:
    """Schritt 3: Zielposition umsetzen (schliessen, Positionslimit, Groesse, eroeffnen)."""
    led = w.ledger
    pc = cfg.paper
    cps = cfg.engine.cost_per_side
    t_iso = _iso(int(w.tclose[i]))
    price = float(w.close[i])
    cur = _side(led)
    if w.mode == "closing":
        raw = 0
        override = "Stufe %s nicht aktiv - nur glattstellen" % (
            "'%s'" % w.stage if w.stage else "unbekannt (kein desk.json-Eintrag)")
    else:
        raw = int(w.pos[i])
        override = None
        if raw != 0 and day is not None and day.locked:
            override = "Tagesverlust-Sperre aktiv (flat bis zum naechsten UTC-Tag)"
    target = 0 if override else raw
    if target == cur:
        led["entry_blocked"] = None
        return
    label = _label(led)
    if cur != 0:
        why = "%s: Position %s -> %s (Signal %s) @ %s" % (label, _side_txt(cur), _side_txt(target),
                                                         _side_txt(raw), _price(price))
        if override:
            why += "; Grund: " + override
        _close_position(led, price, t_iso, why, cps)
        w.closed += 1
        res.trades_closed += 1
    if target == 0:
        led["entry_blocked"] = None
        return
    n_open = _count_open(ledgers)
    if not risk.can_open(n_open, pc):
        if led.get("entry_blocked") != "limit":
            txt = risk.check_limits_text(n_open, pc) or (
                "Positionslimit (%d) erreicht - kein Einstieg" % int(pc.max_open_positions))
            _event(led, t_iso, "limit", "%s: %d offene Positionen ueber alle Strategien, Signal %s @ %s - "
                   "bleibt flat" % (txt, n_open, _side_txt(target), _price(price)), res)
            led["entry_blocked"] = "limit"
        return
    equity = portfolio_equity(ledgers, None, capital)
    notional = float(risk.position_notional(equity, pc))
    if not notional > 0.0:
        if led.get("entry_blocked") != "equity":
            _event(led, t_iso, "equity", "Portfolio-Equity %.2f <= 0 - kein Einstieg (Signal %s)"
                   % (equity, _side_txt(target)), res)
            led["entry_blocked"] = "equity"
        return
    why = "%s: Position %s -> %s @ %s, Nominal %.2f (Portfolio-Equity %.2f)" % (
        label, _side_txt(0), _side_txt(target), _price(price), notional, equity)
    _open_position(led, target, price, t_iso, notional, why, cps)
    led["entry_blocked"] = None
    w.opened += 1
    res.trades_opened += 1


def _unit_return(cfg: Any, w: _Work, i: int) -> None:
    """Schritt 4: r der VORHERIGEN Bar mit der tatsaechlichen Paper-Position anhaengen."""
    led = w.ledger
    c_prev, c, s_prev, s_pp, t_prev = w.pending
    started = led["started_close_utc"]
    # erst ab der ersten Paper-Bar (die Anlage-Bar selbst war nie gehandelt)
    if t_prev is not None and started is not None and t_prev >= started:
        r = float(drift.unit_return_step(c_prev, c, s_prev, s_pp, cfg.engine, led["tf"]))
        led["unit_returns"].append({"close_utc": t_prev, "r": r + 0.0})
    led["prev_pos"] = int(s_prev)
    led["last_pos"] = _side(led)
    w.pending = None


# ---------------------------------------------------------------------------
# Tick
# ---------------------------------------------------------------------------
def _kill_abort(res: TickResult, shout: LogFn, written: Optional[List[Path]] = None) -> TickResult:
    """KILL erkannt: nichts (weiter) schreiben, Exit 0."""
    res.kill = True
    res.exit_code = 0
    res.changed_files = list(written or [])
    res.processed_bars = res.trades_opened = res.trades_closed = 0
    res.events, res.stopped = [], []
    res.strategies, res.equity, res.day, res.locked = [], None, None, False
    if written:
        msg = ("KILL aktiv (state/KILL) waehrend des Schreibens - paper-tick gestoppt, %d Datei(en) schon "
               "geschrieben, der Rest nicht gebucht (jeder Ledger hat sein eigenes last_close_utc)" % len(written))
    else:
        msg = KILL_TEXT
    shout("!!! " + msg)
    res.notes.append(msg)
    res.notes.append(KILL_HINT)
    return res


def run_tick(cfg: Any, *, bars_provider: Optional[BarsProvider] = None, now: Optional[datetime] = None,
             log: Optional[LogFn] = None, alarm: Optional[LogFn] = None) -> TickResult:
    """Ein paper-tick (siehe Modul-Docstring). Gibt immer ein TickResult zurueck.

    bars_provider(strategy_dict, cfg) -> Bars (Standard: data.load_bars mit Kopie von cfg,
    Quelle/tf aus dem Eintrag). now nur fuer Tests (Standard: UTC jetzt); Bars mit
    T_close > now werden ignoriert. log: Fortschrittszeilen (Standard: still), alarm:
    Alarme (Standard: stderr). Kaputte Dateien -> errors + exit_code 1, nichts geschrieben.
    """
    say = log or (lambda _m: None)
    shout = alarm or _default_alarm
    now_ms = _ms(now) if now is not None else _ms(datetime.now(timezone.utc))
    res = TickResult(now_utc=_iso(now_ms), max_open_positions=int(cfg.paper.max_open_positions))
    if risk.kill_active(cfg):
        return _kill_abort(res, shout)
    provider = bars_provider or _default_provider(now_ms)
    try:
        return _run(cfg, res, provider, now_ms, say, shout)
    except (DataError, ValueError) as exc:
        res.errors.append(_ascii("%s: %s" % (type(exc).__name__, exc)))
        res.exit_code = 1
        return res


def _setup(cfg: Any, w: _Work, ledgers: Dict[str, Dict[str, Any]], provider: BarsProvider, now_ms: int,
           res: TickResult) -> None:
    """Bars laden, Ledger anlegen (ohne Rueckwaertshandel) oder neue Bars bestimmen."""
    st = w.st
    led = ledgers.get(w.sid)
    tf = str((led or {}).get("tf") or st.get("tf") or cfg.data.tf)
    tf_ms(tf)
    bars = provider(st, cfg)
    if bars is None or not hasattr(bars, "df"):
        raise DataError("bars_provider lieferte keine Bars")
    if str(bars.tf) != tf:
        raise DataError("Bars haben Timeframe %s, die Strategie %s" % (bars.tf, tf))
    topen, tclose = _bar_times(bars, tf)
    if len(topen) == 0:
        raise DataError("keine Bars geladen")
    if len(topen) > 1 and not bool(np.all(np.diff(topen) > 0)):
        raise DataError("Bars nicht streng aufsteigend sortiert")
    k = int(np.searchsorted(tclose, now_ms, side="right"))
    if k == 0:
        raise DataError("keine geschlossene Bar bis %s" % _iso(now_ms))
    if k < len(topen):
        bars = Bars(bars.df.iloc[:k], bars.symbol, bars.tf, bars.source, dict(getattr(bars, "meta", {}) or {}))
        topen, tclose = topen[:k], tclose[:k]
    close = bars.close
    if not bool(np.all(np.isfinite(close) & (close > 0))):
        raise DataError("ungueltige Schlusskurse (nicht endlich oder <= 0)")
    w.bars, w.topen, w.tclose, w.close = bars, topen, tclose, close
    if w.mode == "active":
        w.tpl = strategies.get(base_template(st.get("template") or (led or {}).get("template")))
        w.grid_tpl, w.grid_desc = _grid_template(w.tpl, st)
    if led is None or led.get("last_close_utc") is None:
        params = w.tpl.check_params(st.get("params") or {})
        b0 = k - 1
        led = _new_ledger(w.sid, st, w.tpl, params, bars, int(tclose[b0]), float(close[b0]), tf)
        _event(led, led["last_close_utc"], "created",
               "Ledger angelegt bei der letzten geschlossenen Bar %s (Close %s), Parameter %s - kein "
               "Rueckwaertshandel, gehandelt wird ab der naechsten Bar"
               % (led["last_close_utc"], _price(close[b0]), _fmt_params(params)), res)
        w.ledger = led
        _reoptimize(cfg, w, led, b0, res)
        w.created = True
        w.new_idx = []
    else:
        last = _parse_iso(led["last_close_utc"], "%s: last_close_utc" % w.sid)
        start = int(np.searchsorted(tclose, last, side="right"))
        w.new_idx = list(range(start, k))
        if w.mode == "active" and w.new_idx:
            w.pos = w.tpl.position_fn(bars, w.tpl.check_params(led["params"]))
        w.ledger = led
    ledgers[w.sid] = led


def _summary(w: _Work) -> Dict[str, Any]:
    led = w.ledger
    out: Dict[str, Any] = {"id": w.sid, "stage": w.stage, "mode": w.mode, "error": w.error,
                           "created": w.created, "bars": w.n_new, "opened": w.opened, "closed": w.closed,
                           "reopt": list(w.reopt)}
    if led is not None:
        out.update({"status": led["status"], "last_close_utc": led["last_close_utc"],
                    "position": copy.deepcopy(led["position"]), "unrealized": unrealized_pnl(led),
                    "realized_pnl": float(led["realized_pnl"]), "params": dict(led["params"])})
    return out


def _run(cfg: Any, res: TickResult, provider: BarsProvider, now_ms: int, say: LogFn, shout: LogFn) -> TickResult:
    pc = cfg.paper
    now_iso = _iso(now_ms)
    desk = load_desk(cfg)
    ledgers = _load_all_ledgers(cfg)
    pf_old = load_portfolio(cfg)
    capital = float(pf_old["capital"]) if pf_old else float(pc.capital)
    res.capital = capital
    if pf_old and capital != float(pc.capital):
        res.notes.append("Kapital laut portfolio.json %.2f weicht von der Config (%.2f) ab - der gespeicherte "
                         "Wert gilt" % (capital, float(pc.capital)))
    if pf_old and pf_old.get("kill_seen"):
        res.notes.append("KILL war aktiv - verpasste Bars werden jetzt nachgeholt")
    day = risk.DayState.from_dict(pf_old["day"]) if pf_old and pf_old.get("day") is not None else None

    # --- Auswahl: aktive Strategien + nur noch glattzustellende Ledger
    desk_st = desk["strategies"]
    works: List[_Work] = []
    desk_fix: Dict[str, str] = {}
    active_ids = sorted(sid for sid, st in desk_st.items() if st.get("stage") in ACTIVE_STAGES)
    for sid in active_ids:
        st = dict(desk_st[sid])
        st.setdefault("id", sid)
        led = ledgers.get(sid)
        if led is not None and led["status"] == STATUS_STOPPED:
            stop = led.get("stop") or {}
            res.strategies.append({"id": sid, "stage": st.get("stage"), "mode": "stopped", "status": STATUS_STOPPED,
                                   "error": None, "created": False, "bars": 0, "opened": 0, "closed": 0,
                                   "reopt": [], "stop": copy.deepcopy(stop),
                                   "realized_pnl": float(led["realized_pnl"])})
            if "paper_stopped" not in desk_st[sid]:
                desk_fix[sid] = str(stop.get("reason") or "Drift-Kill")
            continue
        works.append(_Work(sid, st, "active", st.get("stage")))
    active_set = set(active_ids)
    for sid in sorted(ledgers):
        led = ledgers[sid]
        if sid in active_set or led["status"] != STATUS_ACTIVE or not led.get("position"):
            continue
        entry = desk_st.get(sid)
        if isinstance(entry, dict):
            st = dict(entry)
            st.setdefault("id", sid)
        else:
            st = {"id": sid, "symbol": led["symbol"], "template": led["template"], "tf": led["tf"],
                  "source": led.get("source"), "params": dict(led["params"])}
        works.append(_Work(sid, st, "closing", entry.get("stage") if isinstance(entry, dict) else None))
    works.sort(key=lambda x: x.sid)
    res.active = sum(1 for w in works if w.mode == "active")
    if not active_ids:
        res.notes.append("keine aktiven Strategien in desk.json (Stufen %s) - nichts zu buchen"
                         % "/".join(ACTIVE_STAGES))
    elif res.active == 0:
        res.notes.append("alle aktiven Strategien sind gestoppt (Drift-Kill) - nichts zu buchen")

    # --- Bars laden, Ledger anlegen (Fehler je Strategie isoliert)
    for w in works:
        try:
            _setup(cfg, w, ledgers, provider, now_ms, res)
            say("%s: %d neue Bar(s)%s" % (w.sid, len(w.new_idx), " (Ledger angelegt)" if w.created else ""))
        except Exception as exc:  # noqa: BLE001 - Fehler einer Strategie stoppt die anderen nicht
            w.error = _ascii("%s: %s" % (type(exc).__name__, exc))
            w.ledger = ledgers.get(w.sid)
            res.errors.append("%s: %s" % (_ascii(w.sid), w.error))
            say("%s: FEHLER %s" % (w.sid, w.error))
    by_id = {w.sid: w for w in works}

    # --- globale Zeitachse
    items = sorted(((int(w.tclose[i]), w.sid, i) for w in works if w.error is None for i in w.new_idx),
                   key=lambda x: (x[0], x[1]))
    g = 0
    while g < len(items):
        t_ms = items[g][0]
        h = g
        while h < len(items) and items[h][0] == t_ms:
            h += 1
        group = [(by_id[sid], i) for _, sid, i in items[g:h]]
        g = h
        eq_before = portfolio_equity(ledgers, None, capital)
        for w, i in group:
            _mark(cfg, w, i)
        eq_after = portfolio_equity(ledgers, None, capital)
        day, newly = risk.day_step(day, _dt(t_ms), eq_before, eq_after, pc)
        if newly:
            _day_lock(cfg, t_ms, day, ledgers, by_id, res)
        for w, i in group:
            if w.mode == "active" and _reopt_due(w.ledger, t_ms, pc):
                _reoptimize(cfg, w, w.ledger, i, res)
            _signal(cfg, w, i, ledgers, day, capital, res)
        for w, i in group:
            _unit_return(cfg, w, i)
        res.processed_bars += len(group)

    # --- Drift-Kill nach allen Bars
    cps = cfg.engine.cost_per_side
    stops: Dict[str, Tuple[str, str]] = {}
    alarms: List[str] = []
    for w in works:
        led = w.ledger
        if w.mode != "active" or w.error is not None or w.n_new == 0 or led["status"] != STATUS_ACTIVE:
            continue
        dres = drift.check(led["unit_returns"], w.st.get("wf"), pc)
        if not dres.kill:
            continue
        reason = _ascii(dres.reason)
        t_iso = led["last_close_utc"]
        if led.get("position"):
            _close_position(led, float(led["last_price"]), t_iso, "Drift-Kill: " + reason, cps)
            led["last_pos"] = 0
            w.closed += 1
            res.trades_closed += 1
        led["status"] = STATUS_STOPPED
        led["stop"] = {"utc": now_iso, "close_utc": t_iso, "reason": reason,
                       "z": None if dres.z is None else float(dres.z), "dd": float(dres.dd)}
        _event(led, t_iso, "drift_kill", "Drift-Kill: %s - Strategie gestoppt (nur Paper)" % reason, res)
        res.stopped.append(w.sid)
        stops[w.sid] = (reason, str(w.stage))
        alarms.append(drift.alarm_text(w.sid, dres))

    # --- KILL erneut pruefen, dann schreiben (Ledger -> portfolio.json -> desk.json)
    if risk.kill_active(cfg):
        return _kill_abort(res, shout)
    written: List[Path] = []
    try:
        for sid in sorted(ledgers):
            path = ledger_path(cfg, sid)
            text = _dump(ledgers[sid])
            if _same_text(path, text):
                continue
            if risk.kill_active(cfg):
                return _kill_abort(res, shout, written)
            _atomic_write(path, text)
            written.append(path)
        pf_new = {"schema": PORTFOLIO_SCHEMA, "capital": capital, "last_tick_utc": now_iso,
                  "day": day.to_dict() if day is not None else None, "kill_seen": False}
        strip = lambda d: {k: v for k, v in d.items() if k != "last_tick_utc"}  # noqa: E731
        if written or (pf_old is None and ledgers) or (pf_old is not None and strip(pf_old) != strip(pf_new)):
            if risk.kill_active(cfg):
                return _kill_abort(res, shout, written)
            _atomic_write(portfolio_path(cfg), _dump(pf_new))
            written.append(portfolio_path(cfg))
        if stops or desk_fix:
            if risk.kill_active(cfg):
                return _kill_abort(res, shout, written)
            fresh = load_desk(cfg)
            changed = False
            for sid in sorted(set(stops) | set(desk_fix)):
                entry = fresh["strategies"].get(sid)
                if not isinstance(entry, dict) or "paper_stopped" in entry:
                    continue
                reason = stops[sid][0] if sid in stops else desk_fix[sid]
                stage = entry.get("stage")
                entry["paper_stopped"] = {"utc": now_iso, "reason": reason}
                entry.setdefault("history", []).append(
                    {"utc": now_iso, "from": stage, "to": stage, "reason": "drift-kill: %s" % reason})
                changed = True
            if changed:
                fresh["updated_utc"] = now_iso
                save_desk(cfg, fresh)
                written.append(desk_path(cfg))
    except (OSError, DataError) as exc:
        res.errors.append(_ascii("Schreibfehler (%s: %s) - %d Datei(en) schon geschrieben; der naechste Tick "
                                 "holt den Rest nach, ohne doppelt zu buchen" % (type(exc).__name__, exc,
                                                                                 len(written))))
        res.exit_code = 1
    res.changed_files = written
    for text in alarms:
        shout(text)

    # --- Zusammenfassung
    res.strategies.extend(_summary(w) for w in works)
    res.strategies.sort(key=lambda s: s["id"])
    res.equity = portfolio_equity(ledgers, None, capital)
    res.open_positions = _count_open(ledgers)
    res.day = day.to_dict() if day is not None else None
    res.day_limit = day.start_equity * (1.0 - float(pc.max_daily_loss)) if day is not None else None
    res.locked = bool(day is not None and day.locked)
    n_err_active = sum(1 for w in works if w.mode == "active" and w.error is not None)
    if res.active > 0 and n_err_active == res.active:
        res.exit_code = 1
    return res


# ---------------------------------------------------------------------------
# Ausgabe
# ---------------------------------------------------------------------------
def format_tick(res: TickResult) -> str:
    """ASCII-Zusammenfassung eines Ticks (je Strategie, Portfolio, Tagesverlust, Limits)."""
    lines: List[str] = []
    if res.kill:
        lines.append("paper-tick %s: KILL" % res.now_utc)
        lines.extend(res.notes)
        lines.extend("Fehler: %s" % e for e in res.errors)
        return "\n".join(_ascii(x) for x in lines)
    lines.append("paper-tick %s (nur Paper): %d aktive Strateg., %d neue Bar(s), Trades eroeffnet %d / "
                 "geschlossen %d" % (res.now_utc, res.active, res.processed_bars, res.trades_opened,
                                     res.trades_closed))
    for n in res.notes:
        lines.append("Hinweis: %s" % n)
    for s in res.strategies:
        head = "  %s [%s]" % (s["id"], s.get("stage") or "-")
        if s.get("mode") == "stopped":
            stop = s.get("stop") or {}
            lines.append("%s: GESTOPPT (Drift-Kill %s) - wird nicht gebucht" % (head, stop.get("utc") or ""))
            continue
        if s.get("error"):
            lines.append("%s: FEHLER %s" % (head, s["error"]))
            continue
        if s.get("created"):
            lines.append("%s: Ledger angelegt (letzte Bar %s, Handel ab der naechsten Bar)"
                         % (head, s.get("last_close_utc")))
        else:
            pos = s.get("position")
            ptxt = "flat" if not pos else "%s qty %.6g @ %s (offen %+.2f)" % (
                "long" if pos["side"] > 0 else "short", pos["qty"], _price(pos["entry_price"]),
                s.get("unrealized") or 0.0)
            lines.append("%s%s: %d neue Bar(s) bis %s | Position %s | Trades +%d/-%d | PnL real. %+.2f | %s" % (
                head, " (nur glattstellen)" if s.get("mode") == "closing" else "", s["bars"],
                s.get("last_close_utc"), ptxt, s["opened"], s["closed"], s.get("realized_pnl") or 0.0,
                _fmt_params(s.get("params") or {})))
        for r in s.get("reopt") or []:
            lines.append("      %s" % r)
        if s.get("status") == STATUS_STOPPED:
            lines.append("      !!! durch Drift-Kill gestoppt")
    if res.equity is not None and res.capital:
        lines.append("Portfolio-Equity: %.2f (Kapital %.2f, %+.2f %%)" % (
            res.equity, res.capital, (res.equity / res.capital - 1.0) * 100.0))
    if res.day:
        d = res.day
        state = "GESPERRT (%s) - flat bis zum naechsten UTC-Tag" % d.get("lock_reason") if d.get("locked") else "frei"
        lines.append("Tagesverlust: Tag %s (UTC), Start-Equity %.2f, Sperre bei <= %.2f -> %s" % (
            d.get("utc_date"), float(d.get("start_equity")), float(res.day_limit or 0.0), state))
    lines.append("Offene Positionen: %d/%d" % (res.open_positions, res.max_open_positions))
    if res.events:
        lines.append("Ereignisse (%d):" % len(res.events))
        lines.extend("  - %s" % e for e in res.events[:40])
        if len(res.events) > 40:
            lines.append("  ... und %d weitere (siehe Ledger in state/paper/)" % (len(res.events) - 40))
    if res.stopped:
        lines.append("!!! Drift-Kill: %s" % ", ".join(res.stopped))
    if res.errors:
        lines.append("Fehler (%d):" % len(res.errors))
        lines.extend("  - %s" % e for e in res.errors)
    if res.changed_files:
        lines.append("Geschrieben: %d Datei(en)" % len(res.changed_files))
    else:
        lines.append("Keine Datei geaendert (keine neuen geschlossenen Bars)")
    return "\n".join(_ascii(x) for x in lines)
