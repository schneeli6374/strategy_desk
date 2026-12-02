"""Basis der Strategie-Templates (SPEC §4).

Ein Template beschreibt eine Strategie-Familie: Name, Parameter-Achsen
(Name -> aufsteigende Werteliste), Standardparameter, die rohe Positionsfunktion
und zwei kurze Texte (Edge: warum soll das funktionieren? Wer verliert: wer steht
auf der Gegenseite?).

Konventionen:

* Achsen: dict Name -> Tupel aufsteigender, endlicher Zahlen (int oder float, kein
  bool). Die Liste ist zugleich das Sweep-Gitter (``grid()``, immer rechteckig, C-Order
  wie ``engine.param_grid``) und der erlaubte Bereich [min, max] fuer einzelne
  Backtests. Eine Achse, deren Werte alle ganzzahlig (int) sind, ist eine int-Achse:
  dort sind nur ganzzahlige Werte erlaubt (20 und 20.0 gleichwertig, Ergebnis int).
  Sonst float-Achse (Ergebnis float, 3 -> 3.0).
* ``positions(bars, params)`` ist roh: bekommt bereits gepruefte, vollstaendige
  Parameter und liefert ein float64-Array der Laenge len(bars) mit Werten {-1, 0, +1}.
  Kausal: pos[t] haengt nur von Daten bis einschliesslich close[t] ab; Warm-up
  (Indikator NaN) -> 0.
* ``position_fn(bars, params)`` ist die oeffentliche, gepruefte Variante (Params
  pruefen und vervollstaendigen, Positionen berechnen, Positionen pruefen). Diese
  Funktion nutzen lab, engine.returns_matrix und sweep.
"""
from __future__ import annotations

import math
import numbers
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Mapping, Optional, Tuple

import numpy as np

from .. import engine

__all__ = ["Template", "latch"]


def _is_number(v: Any) -> bool:
    return isinstance(v, numbers.Real) and not isinstance(v, (bool, np.bool_))


def _fmt_value(v: Any) -> str:
    return repr(float(v)) if isinstance(v, float) else str(v)


def latch(events: np.ndarray) -> np.ndarray:
    """Zustand halten (ffill): events[t] = neuer Zustand oder NaN (= Zustand halten).

    Startzustand 0. Liefert ein neues float64-Array gleicher Laenge. Kausal: der
    Zustand an t haengt nur von events[0..t] ab. Beispiel: [nan, 1, nan, 0, nan, -1]
    -> [0, 1, 1, 0, 0, -1].
    """
    ev = np.asarray(events, dtype=np.float64)
    n = ev.shape[0]
    idx = np.where(np.isnan(ev), -1, np.arange(n))
    np.maximum.accumulate(idx, out=idx)
    out = np.zeros(n, dtype=np.float64)
    has = idx >= 0
    out[has] = ev[idx[has]]
    return out + 0.0  # -0.0 -> +0.0


@dataclass(frozen=True)
class Template:
    """Strategie-Template (SPEC §4); siehe Modul-Docstring fuer die Konventionen."""

    name: str
    axes: Dict[str, Tuple]
    defaults: Dict[str, Any]
    positions: Callable[[Any, Dict[str, Any]], np.ndarray]
    edge: str = ""
    who_loses: str = ""
    description: str = ""

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name or not self.name.isascii() \
                or any(ch.isspace() for ch in self.name) or "=" in self.name:
            raise ValueError("Template-Name muss ein nicht leerer ASCII-Text ohne Leerzeichen sein, nicht %s"
                             % ascii(self.name))
        if not callable(self.positions):
            raise ValueError("Template '%s': positions muss aufrufbar sein" % self.name)
        if not isinstance(self.axes, Mapping):
            raise ValueError("Template '%s': axes muss ein dict Name -> Werteliste sein" % self.name)
        axes: Dict[str, Tuple] = {}
        for key, vals in self.axes.items():
            if not isinstance(key, str) or not key:
                raise ValueError("Template '%s': Achsenname muss ein nicht leerer String sein, nicht %s"
                                 % (self.name, ascii(key)))
            if isinstance(vals, np.ndarray):
                vals = vals.tolist()
            if not isinstance(vals, (list, tuple, range)) or len(vals) == 0:
                raise ValueError("Template '%s': Achse '%s' braucht eine nicht leere Werteliste"
                                 % (self.name, key))
            vals = tuple(v.item() if isinstance(v, np.generic) else v for v in vals)
            for v in vals:
                if not _is_number(v) or not math.isfinite(float(v)):
                    raise ValueError("Template '%s': Achse '%s' enthaelt keinen endlichen Zahlenwert: %s"
                                     % (self.name, key, ascii(v)))
            if any(not (a < b) for a, b in zip(vals, vals[1:])):
                raise ValueError("Template '%s': Achse '%s' muss streng aufsteigend sein: %s"
                                 % (self.name, key, ascii(vals)))
            axes[key] = vals
        object.__setattr__(self, "axes", axes)
        if not isinstance(self.defaults, Mapping):
            raise ValueError("Template '%s': defaults muss ein dict sein" % self.name)
        missing = [k for k in axes if k not in self.defaults]
        if missing:
            raise ValueError("Template '%s': Standardwert fehlt fuer %s" % (self.name, ", ".join(missing)))
        # prueft unbekannte Namen, Bereich und Typ der Standardwerte
        object.__setattr__(self, "defaults", self._normalize(self.defaults, what="Standardwert"))
        for attr in ("edge", "who_loses", "description"):
            if not isinstance(getattr(self, attr), str):
                raise ValueError("Template '%s': %s muss ein Text sein" % (self.name, attr))

    # ------------------------------------------------------------------ Gitter
    def grid(self) -> Tuple[List[Dict[str, Any]], Tuple[int, ...]]:
        """Rechteckiges Sweep-Gitter = engine.param_grid(axes): (Liste Param-Dicts, Form)."""
        return engine.param_grid(self.axes)

    def is_int_axis(self, key: str) -> bool:
        """True, wenn alle Werte der Achse ganze Zahlen (int) sind."""
        return all(isinstance(v, numbers.Integral) for v in self.axes[key])

    def bounds(self, key: str) -> Tuple[Any, Any]:
        """Erlaubter Bereich (min, max) einer Achse."""
        vals = self.axes[key]
        return vals[0], vals[-1]

    # ------------------------------------------------------------------ Params
    def _normalize(self, params: Mapping, what: str = "Parameter") -> Dict[str, Any]:
        unknown = [k for k in params if k not in self.axes]
        if unknown:
            raise ValueError("Template '%s': unbekannter Parameter %s (erlaubt: %s)" % (
                self.name, ", ".join(ascii(k) for k in unknown), ", ".join(self.axes) or "keine"))
        out: Dict[str, Any] = {}
        for key in self.axes:
            if key not in params:
                out[key] = self.defaults[key]
                continue
            out[key] = self._check_value(key, params[key], what)
        return out

    def _check_value(self, key: str, value: Any, what: str) -> Any:
        lo, hi = self.bounds(key)
        is_int = self.is_int_axis(key)
        if isinstance(value, np.generic):
            value = value.item()
        kind = "ganze Zahl" if is_int else "Zahl"
        if not _is_number(value) or not math.isfinite(float(value)):
            raise ValueError("Template '%s': %s %s=%s ist keine endliche %s" % (
                self.name, what, key, ascii(value), kind))
        if is_int:
            if not isinstance(value, numbers.Integral):
                if not float(value).is_integer():
                    raise ValueError("Template '%s': %s %s=%s muss ganzzahlig sein" % (
                        self.name, what, key, ascii(value)))
                value = int(float(value))
            value = int(value)
        else:
            value = float(value)
        if not (lo <= value <= hi):
            raise ValueError("Template '%s': %s %s=%s ausserhalb des erlaubten Bereichs [%s, %s]" % (
                self.name, what, key, _fmt_value(value), _fmt_value(lo), _fmt_value(hi)))
        return value

    def check_params(self, params: Optional[Mapping] = None) -> Dict[str, Any]:
        """Prueft und vervollstaendigt Parameter (neues dict in Achsen-Reihenfolge).

        Fehlende -> defaults; unbekannter Name -> ValueError; keine endliche Zahl
        (str, bool, nan, inf) -> ValueError; int-Achse mit nicht ganzzahligem Wert ->
        ValueError; Wert ausserhalb [min, max] der Achse -> ValueError.
        """
        if params is None:
            params = {}
        if not isinstance(params, Mapping):
            raise ValueError("Template '%s': Parameter als dict erwartet, nicht %s" % (
                self.name, type(params).__name__))
        return self._normalize(params)

    # ------------------------------------------------------------------ Positionen
    def position_fn(self, bars: Any, params: Optional[Mapping] = None) -> np.ndarray:
        """check_params + positions + engine.validate_positions (float64, Laenge len(bars))."""
        p = self.check_params(params)
        pos = engine.validate_positions(self.positions(bars, p), len(bars))
        if pos.ndim != 1:
            raise ValueError("Template '%s': positions muss 1D sein, nicht %dD" % (self.name, pos.ndim))
        return pos

    # ------------------------------------------------------------------ Text
    def summary(self) -> str:
        """Eine Zeile: Name, Achsen mit Bereich und Defaults (ASCII)."""
        parts = []
        for key, vals in self.axes.items():
            parts.append("%s %s (Std %s)" % (key, ",".join(_fmt_value(v) for v in vals),
                                             _fmt_value(self.defaults[key])))
        return "%s: %s" % (self.name, "; ".join(parts) if parts else "keine Parameter")
