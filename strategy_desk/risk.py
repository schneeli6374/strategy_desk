"""Risikoschicht der Paper-Engine (SPEC 9 "Risiko-Regeln", Phase 7a).

Reine Funktionen ohne Seiteneffekte - einzige Ausnahme ist ``kill_active``,
das nur prueft, ob die Datei state/KILL existiert. Echtgeld-Handel ist nicht
Teil dieses Projekts (SPEC 0/9); alle Regeln gelten fuer Paper-Positionen.

Regeln (Standardwerte aus ``config.PaperConfig``):

* Positionsgroesse = min(Anteil Kapital je Trade, Max. Risiko je Trade /
  Worst-Case-Bewegung) der aktuellen Portfolio-Equity, also standardmaessig
  min(10 %, 1 % / 5 % = 20 %) = 10 %. Equity <= 0 -> Groesse 0.
* Max. Tagesverlust: faellt die Portfolio-Equity auf oder unter
  start_equity * (1 - max_daily_loss), wird der Tag gesperrt (Grenzfall
  "genau gleich" sperrt, Vergleich mit <=). Die Sperre gilt bis zum ersten
  Bar-Close mit einem neuen UTC-Datum, also bis 00:00 UTC des Folgetags.
* Max. offene Positionen ueber alle Strategien: Einstieg nur, wenn
  offene Positionen < max_open_positions.
* Kill-Switch: existiert state/KILL, wird nichts gebucht.

Zeitzonen-Entscheidung: alle Tagesgrenzen sind strikt UTC. Zeitpunkte mit
Zeitzone werden nach UTC umgerechnet; Zeitpunkte OHNE Zeitzone (naive
datetime) gelten als UTC - wie im restlichen Projekt (data.py: "ohne
Zeitzone gilt UTC"). Es wird nie die lokale Zeitzone des Rechners benutzt.
"""

from __future__ import annotations

import datetime as _dt
import math
import numbers
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Optional, Tuple

from .config import PaperConfig
from .net import DataError

KILL_FILENAME = "KILL"
KILL_ALARM = "KILL aktiv (state/KILL) - paper-tick gestoppt, nichts gebucht"


def _finite(name: str, value: Any) -> float:
    """Zahl pruefen: endlich und kein bool, sonst ValueError (nie Zahlen erfinden)."""
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        raise ValueError("%s muss eine Zahl sein, nicht %r" % (name, value))
    val = float(value)
    if not math.isfinite(val):
        raise ValueError("%s muss endlich sein, nicht %r" % (name, value))
    return val


# ---------------------------------------------------------------- Positionsgroesse

def position_notional(equity: float, pc: PaperConfig) -> float:
    """Nominalwert einer neuen Position in Kapital-Einheiten (SPEC 9).

    = max(0, min(risk_frac_capital * equity, max_risk_per_trade * equity / worst_case_move)).
    Equity <= 0 -> 0. Nicht endliche Equity oder worst_case_move <= 0 -> ValueError.
    """
    eq = _finite("equity", equity)
    wcm = _finite("paper.worst_case_move", pc.worst_case_move)
    if wcm <= 0:
        raise ValueError("paper.worst_case_move muss > 0 sein, nicht %r" % pc.worst_case_move)
    if eq <= 0:
        return 0.0
    by_capital = _finite("paper.risk_frac_capital", pc.risk_frac_capital) * eq
    by_risk = _finite("paper.max_risk_per_trade", pc.max_risk_per_trade) * eq / wcm
    return max(0.0, min(by_capital, by_risk))


# ---------------------------------------------------------------- Positionslimit

def can_open(open_positions: int, pc: PaperConfig) -> bool:
    """True, wenn bei ``open_positions`` offenen Positionen (alle Strategien) ein Einstieg erlaubt ist."""
    if isinstance(open_positions, bool) or not isinstance(open_positions, numbers.Integral) or open_positions < 0:
        raise ValueError("open_positions muss eine ganze Zahl >= 0 sein, nicht %r" % (open_positions,))
    return int(open_positions) < pc.max_open_positions


def check_limits_text(open_positions: int, pc: PaperConfig) -> str:
    """ASCII-Begruendung fuer das Positionslimit; leerer Text, wenn ein Einstieg erlaubt ist."""
    if can_open(open_positions, pc):
        return ""
    return "Positionslimit (%d) erreicht - kein Einstieg" % pc.max_open_positions


# ---------------------------------------------------------------- Kill-Switch

def kill_path(cfg: Any) -> Path:
    """Pfad der Kill-Datei: <state>/KILL."""
    return Path(cfg.paths.state) / KILL_FILENAME


def kill_active(cfg: Any) -> bool:
    """True, wenn state/KILL existiert (Datei, Ordner oder auch defekter Symlink).

    Einzige Funktion mit Dateizugriff (nur lesend). Fail-safe: kann der Zustand
    wegen eines Betriebssystemfehlers (z. B. fehlende Rechte) nicht geprueft
    werden, gilt KILL als aktiv - im Zweifel wird nichts gebucht.
    """
    p = kill_path(cfg)
    try:
        return p.exists() or p.is_symlink()
    except OSError:
        return True


# ---------------------------------------------------------------- Tagesverlust

def utc_date(t: _dt.datetime) -> str:
    """UTC-Datum 'YYYY-MM-DD' eines Zeitpunkts (naive datetime gilt als UTC)."""
    if not isinstance(t, _dt.datetime):
        raise ValueError("Zeitpunkt muss ein datetime sein, nicht %r" % (t,))
    if t.tzinfo is not None and t.utcoffset() is not None:
        t = t.astimezone(_dt.timezone.utc)
    return "%04d-%02d-%02d" % (t.year, t.month, t.day)


@dataclass
class DayState:
    """Tageszustand des Portfolios fuer die Tagesverlust-Regel (UTC-Tag)."""

    utc_date: str
    start_equity: float
    locked: bool = False
    lock_reason: str = ""

    def to_dict(self) -> dict:
        return {
            "utc_date": self.utc_date,
            "start_equity": self.start_equity,
            "locked": self.locked,
            "lock_reason": self.lock_reason,
        }

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "DayState":
        """Aus portfolio.json lesen; kaputte Werte -> DataError (nie still reparieren)."""
        if not isinstance(d, Mapping):
            raise DataError("portfolio.json: 'day' muss ein Objekt oder null sein, nicht %r" % (d,))
        missing = [k for k in ("utc_date", "start_equity", "locked") if k not in d]
        if missing:
            raise DataError("portfolio.json: 'day' ohne Feld(er) %s" % ", ".join(missing))
        date = d["utc_date"]
        try:
            if not isinstance(date, str) or _dt.date.fromisoformat(date).isoformat() != date:
                raise ValueError(date)
        except ValueError:
            raise DataError("portfolio.json: day.utc_date ungueltig: %r (erwartet YYYY-MM-DD)" % (date,)) from None
        try:
            start = _finite("day.start_equity", d["start_equity"])
        except ValueError as exc:
            raise DataError("portfolio.json: %s" % exc) from None
        locked = d["locked"]
        if not isinstance(locked, bool):
            raise DataError("portfolio.json: day.locked muss true/false sein, nicht %r" % (locked,))
        reason = d.get("lock_reason", "")
        if reason is None:
            reason = ""
        if not isinstance(reason, str):
            raise DataError("portfolio.json: day.lock_reason muss Text sein, nicht %r" % (reason,))
        return cls(utc_date=date, start_equity=start, locked=locked, lock_reason=reason)


def _next_day(date: str) -> str:
    return (_dt.date.fromisoformat(date) + _dt.timedelta(days=1)).isoformat()


def day_step(
    day: Optional[DayState],
    t_close: _dt.datetime,
    equity_before: float,
    equity_after: float,
    pc: PaperConfig,
) -> Tuple[DayState, bool]:
    """Schritt 2 der globalen Zeitachse (Tagesverlust) fuer den Bar-Close ``t_close``.

    * Neues UTC-Datum (oder noch kein Tag) -> neuer DayState mit
      start_equity = equity_before (Equity vor dem Mark-to-Market dieses
      Zeitpunkts = Ende des Vortags), locked=False. Damit endet eine Sperre
      genau mit dem ersten Bar-Close ab 00:00 UTC des Folgetags.
    * Gleicher Tag und bereits gesperrt -> bleibt gesperrt (newly_locked=False).
    * Sonst: equity_after <= start_equity * (1 - max_daily_loss) -> Sperre
      (Grenzfall "genau gleich" sperrt), newly_locked=True, lock_reason mit Zahlen.

    Ein Bar-Close mit FRUEHEREM UTC-Datum als der gespeicherte Tag (verspaetete
    Bar, z. B. nach einem Datenfehler einer Strategie) zaehlt zum laufenden Tag:
    ein Tag wird nie durch Rueckwaertszeit zurueckgesetzt oder entsperrt.

    Rein funktional: ``day`` wird nicht veraendert, es wird ein neues Objekt
    zurueckgegeben. Rueckgabe: (DayState, newly_locked).
    """
    date = utc_date(t_close)
    before = _finite("equity_before", equity_before)
    after = _finite("equity_after", equity_after)
    mdl = _finite("paper.max_daily_loss", pc.max_daily_loss)

    if day is None or date > day.utc_date:
        cur = DayState(utc_date=date, start_equity=before)
    else:
        cur = DayState(day.utc_date, day.start_equity, day.locked, day.lock_reason)

    if cur.locked:
        return cur, False

    threshold = cur.start_equity * (1.0 - mdl)
    if after <= threshold:
        if cur.start_equity != 0:
            change = "%+.2f %%" % ((after / cur.start_equity - 1.0) * 100.0)
        else:
            change = "n/a"
        cur.locked = True
        cur.lock_reason = (
            "Tagesverlust-Sperre %s: Equity %.2f <= Grenze %.2f (Start %.2f, %s, max. -%.2f %%) "
            "- alle Positionen geschlossen, flat bis %s 00:00 UTC"
            % (cur.utc_date, after, threshold, cur.start_equity, change, mdl * 100.0, _next_day(cur.utc_date))
        )
        return cur, True
    return cur, False
