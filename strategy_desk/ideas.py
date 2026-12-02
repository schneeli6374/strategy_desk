"""Ideen-Modul (SPEC §1, §13): das Sprachmodell schlaegt vor, die Engine rechnet.

Aufgabenteilung (SPEC §1): Das Sprachmodell liefert nur Vorschlaege - Template,
Parameterbereiche (Achsen), Symbole, einen Satz Edge und wer auf der Gegenseite
verliert. Es rechnet NIE Kennzahlen (Sharpe, PF, Return ...); Ideen mit solchen Feldern
werden verworfen. Jede Idee wird streng geprueft (``validate_idea``); Ideen ohne
konkreten Verlierer ("kein nennbarer Verlierer = kein Edge") oder mit unbekanntem
Template werden verworfen und mit Grund geloggt.

API:
  generate_ideas(n, cfg, session=None, log=None) -> IdeaSet
      mit ANTHROPIC_API_KEY: request_ideas (Anthropic-Messages-API per requests, kein
      SDK); ohne Key oder bei Fehlern: eingebaute Liste FALLBACK_IDEAS. Der Nachtlauf
      scheitert nie an den Ideen.
  request_ideas(n, cfg, session=None, sleep=time.sleep) -> List[dict]  (Rohideen)
  validate_idea(raw, idx, source="api") -> Idea   (wirft IdeaRejected(reason))
  idea_template(idea) -> strategies.Template      (nicht registriert, picklebar)
  format_ideas(ideaset) -> str (ASCII), save_ideas(cfg, ideaset) -> Path

Sicherheit: der API-Key wird nur aus der Umgebung gelesen, nur in den Request-Header
gelegt und nie gespeichert, geloggt oder in Fehlermeldungen ausgegeben.
"""
from __future__ import annotations

import dataclasses
import json
import math
import numbers
import os
import re
import tempfile
import time
import unicodedata
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from . import strategies

__all__ = [
    "API_URL",
    "API_VERSION",
    "API_BETA",
    "DEFAULT_MODEL",
    "MAX_TOKENS",
    "MAX_AXIS_VALUES",
    "MAX_GRID_CELLS",
    "METRIC_FIELDS",
    "FALLBACK_IDEAS",
    "Idea",
    "Rejected",
    "IdeaSet",
    "IdeaRejected",
    "IdeasError",
    "schema",
    "build_prompt",
    "request_ideas",
    "validate_idea",
    "generate_ideas",
    "idea_template",
    "format_ideas",
    "save_ideas",
    "ideas_path",
]

API_URL = "https://api.anthropic.com/v1/messages"
API_VERSION = "2026-10-21"
API_BETA = "server-side-fallback-2026-07-01"
DEFAULT_MODEL = "claude-sonnet-5-5"
MAX_TOKENS = 16000
API_TIMEOUT = 600.0          # Sekunden; eine Antwort mit vielen Ideen kann dauern
API_RETRIES = 3              # Wiederholungen bei 429/5xx/529/Verbindungsfehler
RETRY_AFTER_CAP = 120.0      # Retry-After wird hoechstens so lange abgewartet (Sekunden)
MAX_AXIS_VALUES = 10         # Rechenzeit-Schutz: Werte je Achse
MAX_GRID_CELLS = 60          # Rechenzeit-Schutz: Gitterzellen je Idee (= groesstes Basis-Gitter)

# SPEC §1/§13 "Modell rechnet nie": solche Felder auf oberster Ebene -> verwerfen
METRIC_FIELDS = frozenset({
    "sharpe", "sharpe_ratio", "sortino", "calmar", "pf", "profit_factor", "return", "returns",
    "total_return", "expected_return", "annual_return", "cagr", "win_rate", "winrate", "hit_rate",
    "drawdown", "max_drawdown", "mdd", "p_value", "pvalue", "expectancy", "volatility", "alpha",
    "beta", "pnl", "profit", "performance", "backtest",
})

# Generische Floskeln = kein nennbarer Verlierer (Vergleich auf den ganzen Text)
GENERIC_LOSERS = frozenset({
    "niemand", "keiner", "keine", "der markt", "markt", "andere haendler", "andere h\u00e4ndler",
    "andere", "alle", "jeder", "n/a", "na", "none", "unknown", "unbekannt", "nobody", "no one",
    "the market", "market", "other traders", "others", "everyone", "anyone", "-", "?",
})

ALLOWED_KEYS = ("template", "edge", "who_loses", "axes", "symbols")
MAX_TEXT_LEN = 500           # Hoechstlaenge fuer edge und who_loses (Zeichen)
MAX_ABS_VALUE = 10 ** 12     # groessere Achsenwerte sind sicher Unsinn (und Overflow-Schutz)


def _norm_key(key: Any) -> str:
    return re.sub("[^a-z]", "", str(key).lower())


_METRIC_NORM = frozenset(_norm_key(k) for k in METRIC_FIELDS)


class IdeaRejected(ValueError):
    """Eine Rohidee ist ungueltig; ``reason`` ist ein konkreter ASCII-Grund."""

    def __init__(self, reason: str):
        self.reason = reason
        super().__init__(reason)


class IdeasError(RuntimeError):
    """Ideen von der API nicht verfuegbar (HTTP, Ablehnung, kaputte Antwort)."""


@dataclass
class Idea:
    """Eine gepruefte Idee (nur Vorschlag - gerechnet wird von der Engine)."""

    id: str
    template: str
    edge: str
    who_loses: str
    axes: Dict[str, List[Any]]
    symbols: List[str] = field(default_factory=list)
    source: str = "api"

    def to_dict(self) -> Dict[str, Any]:
        return {"id": self.id, "template": self.template, "edge": self.edge,
                "who_loses": self.who_loses, "axes": {k: list(v) for k, v in self.axes.items()},
                "symbols": list(self.symbols), "source": self.source}


@dataclass
class Rejected:
    """Verworfene Rohidee mit Grund."""

    raw: Any
    reason: str


@dataclass
class IdeaSet:
    """Ergebnis von generate_ideas."""

    ideas: List[Idea] = field(default_factory=list)
    rejected: List[Rejected] = field(default_factory=list)
    source: str = "fallback"
    notice: Optional[str] = None
    model: Optional[str] = None


# ---------------------------------------------------------------------------
# Eingebaute Ideenliste (ohne API-Key oder bei API-Fehlern)
# ---------------------------------------------------------------------------
FALLBACK_IDEAS: List[Dict[str, Any]] = [
    {"template": "ema_cross",
     "edge": "Mittelschnelle Trends halten nach dem EMA-Kreuz oft mehrere Tage an, weil Kapital "
             "der Bewegung nur langsam folgt.",
     "who_loses": "Range-Haendler und Gegentrend-Shorts, die den beginnenden Trend zu frueh "
                  "ausverkaufen wollen.",
     "axes": {"fast": [8, 10, 13, 15, 20], "mult": [2.0, 2.5, 3.0]}, "symbols": []},
    {"template": "ema_cross",
     "edge": "Langsame EMA-Kreuze filtern Rauschen und erfassen die grossen, mehrwoechigen "
             "Trendphasen.",
     "who_loses": "Haendler, die nach den ersten Gewinnen gegen den Haupttrend shorten bzw. "
                  "nachkaufen und ausgestoppt werden.",
     "axes": {"fast": [20, 25, 30, 40, 50], "mult": [1.5, 2.0, 2.5]}, "symbols": []},
    {"template": "donchian",
     "edge": "Kurze Ausbrueche aus einer Spanne loesen Stop-Kaskaden aus, die den Preis weiter "
             "in Ausbruchsrichtung treiben.",
     "who_loses": "Haendler mit engen Stops knapp ausserhalb der Spanne, deren Stop-Orders den "
                  "Ausbruch verstaerken.",
     "axes": {"n": [15, 20, 30, 40]}, "symbols": []},
    {"template": "donchian",
     "edge": "Ausbrueche ueber mehrmonatige Hochs/Tiefs ziehen Trendfolger und Liquidationen "
             "nach (Turtle-Prinzip).",
     "who_loses": "Gehebelte Gegenpositionen, die am alten Hoch bzw. Tief liquidiert werden, und "
                  "Range-Verkaeufer am Rand.",
     "axes": {"n": [55, 70, 90, 120]}, "symbols": []},
    {"template": "rsi_revert",
     "edge": "Sehr kurze RSI-Extreme entstehen oft durch Panik- oder FOMO-Market-Orders und "
             "bilden sich binnen Stunden zurueck.",
     "who_loses": "Emotionale Kleinanleger, die nach starken Kerzen per Market-Order hinterher "
                  "kaufen bzw. in Panik verkaufen.",
     "axes": {"n": [7, 10, 14], "thr": [15, 20, 25]}, "symbols": []},
    {"template": "rsi_revert",
     "edge": "Mittlere RSI-Uebertreibungen kehren zum Mittel zurueck, wenn keine neue "
             "Information dahinter steht.",
     "who_loses": "Spaete Momentum-Kaeufer, die nach mehreren gruenen Kerzen ohne neue "
                  "Nachrichten einsteigen.",
     "axes": {"n": [14, 20, 28], "thr": [25, 30, 35]}, "symbols": []},
    {"template": "zscore_revert",
     "edge": "Starke Abweichungen vom kurzen Mittel sind meist Liquiditaetsstoesse grosser "
             "Orders, die danach wieder ausgeglichen werden.",
     "who_loses": "Ungeduldige Grossorder-Geber, die mit Market-Orders das Orderbuch leerkaufen "
                  "und den Preis ueberdehnen.",
     "axes": {"n": [20, 30, 50], "z": [2.0, 2.5, 3.0]}, "symbols": []},
    {"template": "zscore_revert",
     "edge": "Auf laengeren Fenstern ziehen Arbitrageure und Market-Maker ueberdehnte Preise "
             "wieder zum Mittel.",
     "who_loses": "Zwangsverkaeufer bei Liquidationswellen, die unabhaengig vom Preis "
                  "schliessen muessen.",
     "axes": {"n": [50, 80, 120], "z": [1.5, 2.0, 2.5]}, "symbols": []},
    {"template": "tsmom",
     "edge": "Kurzfristiges Zeitreihen-Momentum entsteht, weil Nachrichten nur schrittweise "
             "eingepreist werden.",
     "who_loses": "Haendler, die nach einer Bewegung sofort Gewinne mitnehmen oder zu frueh "
                  "gegen die Richtung wetten.",
     "axes": {"n": [10, 20, 30, 50]}, "symbols": []},
    {"template": "tsmom",
     "edge": "Mehrmonatiges Momentum haelt an, weil Kapitalfluesse der vergangenen "
             "Performance mit Verzoegerung folgen.",
     "who_loses": "Contrarian-Anleger, die lange Abwaertstrends zu frueh kaufen bzw. lange "
                  "Aufwaertstrends zu frueh shorten.",
     "axes": {"n": [80, 120, 180, 250]}, "symbols": []},
]


# ---------------------------------------------------------------------------
# Hilfen
# ---------------------------------------------------------------------------
_TRANSLIT = {"\u00e4": "ae", "\u00f6": "oe", "\u00fc": "ue", "\u00c4": "Ae", "\u00d6": "Oe",
             "\u00dc": "Ue", "\u00df": "ss", "\u2013": "-", "\u2014": "-", "\u2019": "'",
             "\u201c": '"', "\u201d": '"', "\u201e": '"'}


def _ascii(text: Any) -> str:
    s = str(text)
    for k, v in _TRANSLIT.items():
        s = s.replace(k, v)
    return s.encode("ascii", "replace").decode("ascii")


def _short(text: Any, n: int) -> str:
    s = " ".join(_ascii(text).split())
    return s if len(s) <= n else s[: max(0, n - 3)] + "..."


def _is_number(v: Any) -> bool:
    return isinstance(v, numbers.Real) and not isinstance(v, bool)


def _fmt_v(v: Any) -> str:
    return repr(float(v)) if isinstance(v, float) else str(v)


def _now_utc() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _get_key() -> str:
    return (os.environ.get("ANTHROPIC_API_KEY") or "").strip()


def _scrub(text: Any, key: str) -> str:
    """Entfernt den Key aus einem Text (Schutz fuer Fehlermeldungen)."""
    s = str(text)
    if key:
        s = s.replace(key, "***")
    return _ascii(s)


def _model() -> str:
    return (os.environ.get("DESK_MODEL") or "").strip() or DEFAULT_MODEL


# ---------------------------------------------------------------------------
# Pruefung
# ---------------------------------------------------------------------------
def _check_text(name: str, value: str) -> None:
    """Hoechstlaenge und keine Steuerzeichen (ausser dem normalen Leerzeichen)."""
    if len(value) > MAX_TEXT_LEN:
        raise IdeaRejected("%s zu lang (%d > %d Zeichen)" % (name, len(value), MAX_TEXT_LEN))
    for ch in value:
        if ch != " " and (unicodedata.category(ch) in ("Cc", "Cf", "Cs", "Co", "Cn", "Zl", "Zp")
                          or (ch.isspace())):
            raise IdeaRejected("%s enthaelt Steuerzeichen (U+%04X)" % (name, ord(ch)))


def _has_metric_key(value: Any, depth: int = 0) -> bool:
    if depth > 20:
        return False
    if isinstance(value, dict):
        return any(_norm_key(k) in _METRIC_NORM or _has_metric_key(v, depth + 1) for k, v in value.items())
    if isinstance(value, list):
        return any(_has_metric_key(v, depth + 1) for v in value)
    return False


def _check_who_loses(value: Any) -> str:
    if not isinstance(value, str):
        raise IdeaRejected("kein nennbarer Verlierer = kein Edge (who_loses fehlt)")
    _check_text("who_loses", value.strip())
    s = value.strip()
    norm = " ".join(s.lower().split()).strip(" .!")
    if not s:
        raise IdeaRejected("kein nennbarer Verlierer = kein Edge (who_loses leer)")
    if norm in GENERIC_LOSERS:
        raise IdeaRejected("kein nennbarer Verlierer = kein Edge (who_loses generisch: '%s')"
                           % _short(s, 40))
    if len(s) < 15:
        raise IdeaRejected("kein nennbarer Verlierer = kein Edge (who_loses zu unkonkret: '%s')"
                           % _short(s, 40))
    return s


def _check_axes(tpl: Any, raw_axes: Any) -> Dict[str, List[Any]]:
    if not isinstance(raw_axes, dict):
        raise IdeaRejected("axes muss ein Objekt Achsenname -> Werteliste sein")
    for key in raw_axes:
        if key not in tpl.axes:
            raise IdeaRejected("unbekannte Achse '%s' fuer Template '%s' (erlaubt: %s)"
                               % (_short(key, 30), tpl.name, ", ".join(tpl.axes)))
    out: Dict[str, List[Any]] = {}
    cells = 1
    for key in tpl.axes:
        if key not in raw_axes:
            raise IdeaRejected("Achse '%s' fehlt (Template '%s')" % (key, tpl.name))
        vals = raw_axes[key]
        if not isinstance(vals, list):
            raise IdeaRejected("Achse '%s': Werteliste erwartet, nicht %s" % (key, _short(vals, 30)))
        if not vals:
            raise IdeaRejected("Achse '%s' ist leer (mindestens 1 Wert)" % key)
        lo, hi = tpl.bounds(key)
        is_int = tpl.is_int_axis(key)
        clean: List[Any] = []
        for v in vals:
            try:
                ok = _is_number(v) and math.isfinite(float(v)) and abs(v) <= MAX_ABS_VALUE
            except (OverflowError, TypeError, ValueError):
                ok = False
            if not ok:
                raise IdeaRejected("Achse '%s': Wert %s ist keine endliche Zahl im erlaubten Bereich"
                                   % (key, _short(v, 30)))
            if is_int:
                if not float(v).is_integer():
                    raise IdeaRejected("Achse '%s': Wert %s muss ganzzahlig sein" % (key, _fmt_v(v)))
                v = int(float(v))
            else:
                v = float(v)
            if not (lo <= v <= hi):
                raise IdeaRejected("Achse '%s': Wert %s ausserhalb des erlaubten Bereichs [%s, %s]"
                                   % (key, _fmt_v(v), _fmt_v(lo), _fmt_v(hi)))
            clean.append(v)
        clean = sorted(set(clean))
        if len(clean) > MAX_AXIS_VALUES:
            raise IdeaRejected("Achse '%s': zu viele Werte (%d > %d)" % (key, len(clean), MAX_AXIS_VALUES))
        cells *= len(clean)
        out[key] = clean
    if cells > MAX_GRID_CELLS:
        raise IdeaRejected("Gitter zu gross (%d Zellen > %d)" % (cells, MAX_GRID_CELLS))
    return out


def _check_symbols(value: Any) -> List[str]:
    if value is None:
        return []
    if not isinstance(value, list) or not all(isinstance(s, str) for s in value):
        raise IdeaRejected("symbols muss eine Liste von Texten sein, nicht %s" % _short(value, 40))
    out: List[str] = []
    for s in value:
        sym = s.strip().upper()
        if not sym or not sym.isascii() or any(ch.isspace() for ch in sym):
            raise IdeaRejected("symbols: ungueltiges Symbol '%s'" % _short(s, 20))
        if sym not in out:
            out.append(sym)
    return out


def validate_idea(raw: Any, idx: int, source: str = "api") -> Idea:
    """Prueft eine Rohidee und liefert eine Idea (sonst IdeaRejected mit Grund).

    Regeln: Kennzahl-Felder (METRIC_FIELDS) -> verworfen (SPEC 1: das Modell rechnet
    nie); unbekanntes Template; who_loses fehlt/leer/kuerzer als 15 Zeichen/generische
    Floskel -> "kein nennbarer Verlierer = kein Edge"; edge leer; jede Template-Achse muss
    vorkommen, mind. 1 Wert, nur Zahlen in [min, max] der Template-Achse, int-Achsen
    ganzzahlig, keine unbekannten Achsen (Ergebnis aufsteigend, ohne Duplikate); symbols
    Liste von Texten (leer = alle Laufsymbole). idx (ab 1) ergibt die ID: "i01".. fuer die
    API, "f01".. fuer die eingebaute Liste.
    """
    if not isinstance(raw, dict):
        raise IdeaRejected("Idee ist kein Objekt (%s)" % type(raw).__name__)
    extra = [k for k in raw if k not in ALLOWED_KEYS]
    metrics = [k for k in extra if _norm_key(k) in _METRIC_NORM or _has_metric_key(raw[k])]
    if metrics:
        raise IdeaRejected("Idee enthaelt Kennzahlen - das Modell rechnet nie (SPEC 1): %s"
                           % ", ".join(_short(k, 20) for k in metrics))
    if extra:
        raise IdeaRejected("unerlaubtes Feld '%s' - das Modell liefert nur Ideen, keine Kennzahlen (SPEC 1)"
                           % _short(extra[0], 30))
    name = raw.get("template")
    if not isinstance(name, str) or name not in strategies.REGISTRY:
        raise IdeaRejected("unbekanntes Template '%s'" % _short(name, 40))
    tpl = strategies.get(name)
    who = _check_who_loses(raw.get("who_loses"))
    edge = raw.get("edge")
    if not isinstance(edge, str) or not edge.strip():
        raise IdeaRejected("edge fehlt oder ist leer (1 Satz: warum soll das funktionieren?)")
    _check_text("edge", edge.strip())
    axes = _check_axes(tpl, raw.get("axes"))
    symbols = _check_symbols(raw.get("symbols"))
    src = "fallback" if source == "fallback" else "api"
    return Idea(id="%s%02d" % ("f" if src == "fallback" else "i", int(idx)), template=name,
                edge=edge.strip(), who_loses=who, axes=axes, symbols=symbols, source=src)


# ---------------------------------------------------------------------------
# Anthropic-API (requests, kein SDK)
# ---------------------------------------------------------------------------
def schema(template_names: Optional[Sequence[str]] = None) -> Dict[str, Any]:
    """JSON-Schema der Antwort (strukturierte Ausgabe); Bereiche stehen im Prompt."""
    names = list(template_names or strategies.names())
    axis_names: List[str] = []
    for n in names:
        for a in strategies.get(n).axes:
            if a not in axis_names:
                axis_names.append(a)
    item = {
        "type": "object",
        "properties": {
            "template": {"type": "string", "enum": names},
            "edge": {"type": "string"},
            "who_loses": {"type": "string"},
            "axes": {"type": "object",
                     "properties": {a: {"type": "array", "items": {"type": "number"}} for a in axis_names},
                     "additionalProperties": False, "required": []},
            "symbols": {"type": "array", "items": {"type": "string"}},
        },
        "required": list(ALLOWED_KEYS),
        "additionalProperties": False,
    }
    return {"type": "object", "properties": {"ideas": {"type": "array", "items": item}},
            "required": ["ideas"], "additionalProperties": False}


SYSTEM_PROMPT = (
    "Du bist der Ideen-Planer eines deterministischen Backtest-Labors fuer Krypto-Perpetuals. "
    "Aufgabenteilung: Du schlaegst nur vor, welche Strategie-Templates mit welchen "
    "Parameterbereichen auf welchen Symbolen getestet werden sollen. Du rechnest nichts - die "
    "Engine testet jede Idee mit Gebuehren, Slippage, Funding, Walk-forward und "
    "Permutationstests. Nenne deshalb NIE Kennzahlen, Renditen, Sharpe, Profit Factor, "
    "Trefferquoten, Wahrscheinlichkeiten oder Prognosen. Jede Idee braucht einen Satz Edge "
    "(warum soll das funktionieren?) und konkret, wer auf der Gegenseite verliert (eine "
    "benennbare Gruppe mit ihrem Verhalten, nicht 'der Markt' oder 'andere Haendler'). "
    "Ohne nennbaren Verlierer gibt es keinen Edge - solche Ideen werden verworfen. "
    "Antworte nur mit dem verlangten JSON."
)


def build_prompt(n: int, symbols: Sequence[str], template_names: Optional[Sequence[str]] = None) -> str:
    """Aufgabentext: Templates mit Logik, erlaubte Achsenwerte, Symbole, genau n Ideen."""
    lines = ["Erzeuge genau %d unterschiedliche Ideen." % n, "", "Templates (Name, Logik, Achsen):"]
    for name in list(template_names or strategies.names()):
        t = strategies.get(name)
        lines.append("- %s: %s" % (t.name, _ascii(t.description)))
        for key, vals in t.axes.items():
            kind = "ganze Zahlen" if t.is_int_axis(key) else "Zahlen"
            lines.append("    Achse %s (%s): erlaubter Bereich [%s, %s], uebliche Werte %s"
                         % (key, kind, _fmt_v(vals[0]), _fmt_v(vals[-1]), ", ".join(_fmt_v(v) for v in vals)))
    lines += [
        "",
        "Symbole dieses Laufs: %s" % (", ".join(symbols) if symbols else "(keine Vorgabe)"),
        "",
        "Regeln je Idee:",
        "- template: einer der Namen oben.",
        "- axes: JEDE Achse des Templates mit 1 bis %d Werten, nur innerhalb des erlaubten "
        "Bereichs, ganzzahlige Achsen nur mit ganzen Zahlen; hoechstens %d Kombinationen je "
        "Idee; keine Achsen anderer Templates." % (MAX_AXIS_VALUES, MAX_GRID_CELLS),
        "- symbols: Teilmenge der Symbole oben oder leere Liste (= alle).",
        "- edge: genau 1 Satz.",
        "- who_loses: konkret, wer auf der Gegenseite verliert und warum.",
        "- Keine Kennzahlen, keine Prognosen, keine Zahlen ausser den Achsenwerten. Du rechnest "
        "nichts - die Engine testet.",
    ]
    return "\n".join(lines)


def _retry_after(resp: Any) -> Optional[float]:
    headers = getattr(resp, "headers", None) or {}
    try:
        val = headers.get("Retry-After") or headers.get("retry-after")
        return min(RETRY_AFTER_CAP, max(0.0, float(val))) if val else None
    except (TypeError, ValueError, AttributeError):
        return None


def _error_detail(resp: Any) -> str:
    try:
        data = resp.json()
        err = data.get("error") if isinstance(data, dict) else None
        if isinstance(err, dict):
            return "%s: %s" % (err.get("type", "error"), err.get("message", ""))
    except Exception:
        pass
    return str(getattr(resp, "text", "") or "")


def _post(body: Dict[str, Any], key: str, session: Any, retry_pause: float,
          sleep: Callable[[float], None]) -> Dict[str, Any]:
    headers = {
        "x-api-key": key,
        "anthropic-version": API_VERSION,
        "content-type": "application/json",
        "anthropic-beta": API_BETA,
    }
    last = ""
    for attempt in range(API_RETRIES + 1):
        wait = retry_pause * (2 ** attempt)
        try:
            resp = session.post(API_URL, headers=headers, json=body, timeout=API_TIMEOUT)
        except Exception as exc:  # Verbindungsfehler, Timeout
            last = "keine Antwort (%s: %s)" % (type(exc).__name__, _scrub(exc, key)[:200])
        else:
            status = int(getattr(resp, "status_code", 0) or 0)
            if 200 <= status < 300:
                try:
                    data = resp.json()
                except Exception as exc:
                    raise IdeasError("Anthropic-API: URL %s, HTTP-Status %d - Antwort ist kein JSON (%s)"
                                     % (API_URL, status, _scrub(exc, key)[:200])) from None
                if not isinstance(data, dict):
                    raise IdeasError("Anthropic-API: URL %s, HTTP-Status %d - unerwartete Antwort"
                                     % (API_URL, status))
                return data
            detail = _scrub(_error_detail(resp), key)[:300]
            last = "HTTP-Status %d - %s" % (status, detail)
            if status != 429 and status < 500:
                raise IdeasError("Anthropic-API: URL %s, %s" % (API_URL, last))
            ra = _retry_after(resp)
            if ra is not None:
                wait = ra
        if attempt < API_RETRIES:
            sleep(wait)
    raise IdeasError("Anthropic-API: URL %s, nach %d Versuchen: %s" % (API_URL, API_RETRIES + 1, last))


def _request(n: int, cfg: Any, session: Any = None,
             sleep: Callable[[float], None] = time.sleep) -> Tuple[List[Any], str]:
    key = _get_key()
    if not key:
        raise IdeasError("kein ANTHROPIC_API_KEY gesetzt")
    if session is None:
        from .net import default_session

        session = default_session()
    names = strategies.names()
    symbols = [str(s) for s in (getattr(getattr(cfg, "data", None), "symbols", None) or [])]
    model = _model()
    body = {
        "model": model,
        "max_tokens": MAX_TOKENS,
        "fallbacks": "default",
        "system": SYSTEM_PROMPT,
        "messages": [{"role": "user", "content": build_prompt(n, symbols, names)}],
        "output_config": {"format": {"type": "json_schema", "schema": schema(names)}},
    }
    net = getattr(cfg, "net", None)
    pause = float(getattr(net, "retry_pause", 2.0)) if net is not None else 2.0
    data = _post(body, key, session, pause, sleep)
    stop = data.get("stop_reason")
    if stop == "refusal":
        raise IdeasError("Anfrage abgelehnt (refusal)")
    if stop == "max_tokens":
        raise IdeasError("Antwort abgeschnitten (max_tokens)")
    text = None
    content = data.get("content")
    if not isinstance(content, list):
        raise IdeasError("Antwort ohne Liste 'content' (stop_reason %s)" % _short(stop, 30))
    for block in content:
        if isinstance(block, dict) and block.get("type") == "text":
            text = block.get("text")
            break
    if not isinstance(text, str):
        raise IdeasError("Antwort ohne Text-Block (stop_reason %s)" % _short(stop, 30))
    try:
        parsed = json.loads(text)
    except ValueError as exc:
        raise IdeasError("Antwort ist kein gueltiges JSON (%s)" % _ascii(exc)) from None
    if not isinstance(parsed, dict) or not isinstance(parsed.get("ideas"), list):
        raise IdeasError("Antwort ohne Liste 'ideas'")
    used = data.get("model")
    return parsed["ideas"], (str(used) if isinstance(used, str) and used else model)


def request_ideas(n: int, cfg: Any, session: Any = None,
                  sleep: Callable[[float], None] = time.sleep) -> List[Any]:
    """Fragt n Ideen bei der Anthropic-Messages-API an (Rohideen, ungeprueft).

    POST API_URL mit Headern x-api-key (Env ANTHROPIC_API_KEY), anthropic-version,
    content-type, anthropic-beta; Body mit model (Env DESK_MODEL, sonst DEFAULT_MODEL),
    max_tokens, fallbacks, system, messages und output_config.format json_schema (kein
    temperature/top_p/top_k, kein Prefill). Retries bei 429/5xx/529/Verbindungsfehler
    (Retry-After beachtet, max API_RETRIES), sonst IdeasError mit URL + HTTP-Status.
    stop_reason refusal/max_tokens, fehlender Text-Block oder kaputtes JSON -> IdeasError.
    Der Key erscheint nie in Fehlermeldungen.
    """
    return _request(n, cfg, session=session, sleep=sleep)[0]


# ---------------------------------------------------------------------------
# Ideen erzeugen
# ---------------------------------------------------------------------------
def _validate_all(raws: Sequence[Any], source: str, n: int,
                  out: IdeaSet, log: Optional[Callable[[str], None]]) -> None:
    seen: Dict[Tuple, str] = {}
    for i, raw in enumerate(raws, start=1):
        try:
            if len(out.ideas) >= n:
                raise IdeaRejected("mehr als %d Ideen geliefert - ueberzaehlig" % n)
            idea = validate_idea(raw, i, source=source)
            sig = (idea.template, tuple((k, tuple(v)) for k, v in idea.axes.items()), tuple(idea.symbols))
            if sig in seen:
                raise IdeaRejected("doppelte Idee (gleich wie %s)" % seen[sig])
            seen[sig] = idea.id
        except Exception as exc:  # IdeaRejected oder unerwarteter Fehler: nur diese Idee verwerfen
            reason = exc.reason if isinstance(exc, IdeaRejected) else (
                "Pruefung fehlgeschlagen (%s: %s)" % (type(exc).__name__, _short(exc, 120)))
            out.rejected.append(Rejected(raw=raw, reason=reason))
            if log is not None:
                tname = raw.get("template") if isinstance(raw, dict) else None
                log("Idee %d (%s) verworfen: %s" % (i, _short(tname, 30), _ascii(reason)))
            continue
        out.ideas.append(idea)


def _fallback(n: int, out: IdeaSet, log: Optional[Callable[[str], None]]) -> None:
    out.source, out.model = "fallback", None
    _validate_all(FALLBACK_IDEAS[:n], "fallback", n, out, log)


def generate_ideas(n: int, cfg: Any, session: Any = None,
                   log: Optional[Callable[[str], None]] = None) -> IdeaSet:
    """Erzeugt bis zu n gepruefte Ideen; scheitert nie (Fallback auf FALLBACK_IDEAS).

    Ohne ANTHROPIC_API_KEY: kein Netzaufruf, die ersten n eingebauten Ideen. Mit Key:
    request_ideas; IdeasError oder keine einzige gueltige Idee -> eingebaute Liste mit
    Hinweis (Grund in notice). Verworfene Ideen landen mit Grund in IdeaSet.rejected
    (und im log).
    """
    if isinstance(n, bool) or not isinstance(n, numbers.Integral) or n < 1:
        raise ValueError("Anzahl Ideen muss eine ganze Zahl >= 1 sein, nicht %s" % ascii(n))
    n = int(n)
    out = IdeaSet()
    if not _get_key():
        out.notice = "kein ANTHROPIC_API_KEY - eingebaute Ideenliste"
        _fallback(n, out, log)
    else:
        try:
            raws, model = _request(n, cfg, session=session)
        except Exception as exc:  # Nachtlauf scheitert nie am Ideen-Modul (KeyboardInterrupt geht durch)
            text = str(exc) if isinstance(exc, IdeasError) else "%s: %s" % (
                type(exc).__name__, _scrub(exc, _get_key())[:200])
            out.notice = "Ideen-API nicht verfuegbar (%s) - eingebaute Ideenliste" % _ascii(text)
            _fallback(n, out, log)
        else:
            out.source, out.model = "api", model
            _validate_all(raws, "api", n, out, log)
            if not out.ideas:
                out.notice = ("keine gueltige Idee von der API (%d verworfen) - eingebaute Ideenliste"
                              % len(out.rejected))
                _fallback(n, out, log)
            elif len(out.ideas) < n:
                out.notice = "%d von %d Ideen gueltig" % (len(out.ideas), n)
    if n > len(FALLBACK_IDEAS) and out.source == "fallback":
        out.notice = (out.notice or "") + " (nur %d eingebaute Ideen)" % len(FALLBACK_IDEAS)
    if log is not None and out.notice:
        log("Ideen: " + out.notice)
    return out


def idea_template(idea: Idea) -> Any:
    """Template fuer eine Idee: Basis-Template mit den Achsen der Idee (nicht registriert).

    Name "<template>@<id>", axes = Achsen der Idee, defaults = je Achse der mittlere Wert
    (Index len//2), edge/who_loses aus der Idee. Picklebar (positions ist eine Funktion auf
    Modulebene), damit gates es an Worker-Prozesse geben kann.
    """
    base = strategies.get(idea.template)
    axes = {k: tuple(idea.axes[k]) for k in base.axes}
    defaults = {k: v[len(v) // 2] for k, v in axes.items()}
    return dataclasses.replace(base, name="%s@%s" % (idea.template, idea.id), axes=axes,
                               defaults=defaults, edge=idea.edge, who_loses=idea.who_loses)


# ---------------------------------------------------------------------------
# Ausgabe
# ---------------------------------------------------------------------------
def _fmt_axes(axes: Dict[str, Sequence[Any]]) -> str:
    return " ".join("%s=%s" % (k, ",".join(_fmt_v(v) for v in vals)) for k, vals in axes.items())


def format_ideas(ideaset: IdeaSet) -> str:
    """ASCII-Uebersicht: Quelle, Modell, Hinweis, Ideen, verworfene Ideen mit Grund."""
    s = ideaset
    lines = ["Ideen: %d gueltig, %d verworfen | Quelle: %s | Modell: %s"
             % (len(s.ideas), len(s.rejected), s.source, _ascii(s.model) if s.model else "-")]
    if s.notice:
        lines.append("Hinweis: " + _ascii(s.notice))
    lines.append("Das Sprachmodell rechnet nie - alle Kennzahlen kommen aus der Engine (SPEC 1).")
    if s.ideas:
        lines.append("")
        lines.append("%-4s %-14s %-40s %s" % ("id", "template", "achsen", "symbole"))
        for i in s.ideas:
            lines.append("%-4s %-14s %-40s %s" % (i.id, i.template, _short(_fmt_axes(i.axes), 40),
                                                  ",".join(i.symbols) if i.symbols else "alle"))
            lines.append("     edge:         " + _short(i.edge, 110))
            lines.append("     wer verliert: " + _short(i.who_loses, 110))
    if s.rejected:
        lines.append("")
        lines.append("Verworfen:")
        for r in s.rejected:
            tname = r.raw.get("template") if isinstance(r.raw, dict) else None
            lines.append("  - %s: %s" % (_short(tname, 20) if tname is not None else "?", _short(r.reason, 110)))
    return "\n".join(lines)


def ideas_path(cfg: Any) -> Path:
    return Path(cfg.paths.state) / "ideas_latest.json"


def save_ideas(cfg: Any, ideaset: IdeaSet) -> Path:
    """Speichert die Ideenliste atomar als state/ideas_latest.json (UTF-8)."""
    p = ideas_path(cfg)
    p.parent.mkdir(parents=True, exist_ok=True)
    doc = {
        "schema": 1,
        "created_utc": _now_utc(),
        "source": ideaset.source,
        "model": ideaset.model,
        "notice": ideaset.notice,
        "ideas": [i.to_dict() for i in ideaset.ideas],
        "rejected": [{"reason": r.reason, "raw": r.raw} for r in ideaset.rejected],
    }
    text = json.dumps(doc, indent=2, ensure_ascii=False, default=str) + "\n"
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
    return p
