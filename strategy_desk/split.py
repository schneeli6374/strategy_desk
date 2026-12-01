"""Datenaufteilung Entwicklungsfenster / Walk-forward-Bereich (SPEC §6).

Regel: Das erste Trainingsfenster (train_days, Standard 1460 Tage = 4 Jahre) ist das
Entwicklungsfenster fuer Gate 1 und Gate 2. Alles danach ist Walk-forward-Bereich
(Gate 3 + 4, Phase 4b) und muss mindestens wf_min_days Tage (Standard 365) umfassen,
sonst insufficient_data. Gate 1 + 2 laufen NIE auf dem Walk-forward-Bereich, und Ideen
werden nie anhand von Out-of-sample-Daten gegeneinander ausgewaehlt.

Exakte Definition (n = Anzahl Bars, times = Bar-Oeffnungszeiten, aufsteigend):

- t0 = times[0]; D = erster Index mit times[D] >= t0 + train_days Tage
  (np.searchsorted, side="left"). Entwicklungsfenster = Bars [0, D), Walk-forward = [D, n).
- Abbruch mit InsufficientData (Unterklasse von net.DataError, Meldung beginnt mit
  "insufficient_data:"), wenn
    * keine Bars vorhanden sind,
    * die Daten kuerzer als train_days sind (kein Index mit times >= t0 + train_days,
      also D == n: kein einziger Walk-forward-Bar),
    * das Entwicklungsfenster weniger als 2 Bars hat (kein Return berechenbar),
    * die Walk-forward-Spanne (wf_end_time - wf_start_time + 1 Bar) kuerzer als
      wf_min_days Tage ist.
- Tage-Angaben (dev_days, wf_days) = (letzte Bar-Zeit - erste Bar-Zeit + 1 Bar-Laenge)
  in Tagen, also die von den Bars ueberdeckte Zeit (Luecken im Index zaehlen mit).

dev_bars() baut aus dem Split ein NEUES Bars-Objekt nur aus df.iloc[:D] (tiefe Kopie,
eigener leerer Indikator-Cache). Gate 1 + 2 bekommen ausschliesslich dieses Objekt: der
Walk-forward-Bereich ist damit technisch unsichtbar (auch close[D] wird nicht gelesen;
der letzte Per-Bar-Return im Entwicklungsfenster ist nach Engine-Konvention lr[n-1] = 0).
Die Walk-forward-Bars selbst (wf_bars) kommen erst in Phase 4b.
"""
from __future__ import annotations

import math
import numbers
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from . import config as _config
from .net import DataError

__all__ = ["InsufficientData", "Split", "split_dev_wf", "dev_bars", "INSUFFICIENT_PREFIX"]

INSUFFICIENT_PREFIX = "insufficient_data:"
_DAY = pd.Timedelta(days=1)


class InsufficientData(DataError):
    """Zu wenig Daten fuer die Datenaufteilung (Meldung beginnt immer mit "insufficient_data:").

    Unterklasse von net.DataError: wer DataError faengt, faengt auch diesen Fall. Fehlt
    das Praefix in der uebergebenen Meldung, wird es ergaenzt.
    """

    def __init__(self, message: str = ""):
        text = str(message).strip()
        if not text.startswith(INSUFFICIENT_PREFIX):
            text = ("%s %s" % (INSUFFICIENT_PREFIX, text)).rstrip()
        self.detail = text[len(INSUFFICIENT_PREFIX):].strip()
        super().__init__(text)


@dataclass
class Split:
    """Ergebnis der Datenaufteilung (nur Metadaten, keine Daten).

    n_total: Anzahl Bars gesamt; dev_end: D (exklusiv) = Index des ersten Walk-forward-Bars;
    dev_start_time / dev_end_time: Oeffnungszeit der ersten / letzten Bar des
    Entwicklungsfensters; wf_start_time / wf_end_time: dasselbe fuer den Walk-forward-
    Bereich; dev_days / wf_days: ueberdeckte Tage (inkl. Laenge der letzten Bar);
    n_dev = D, n_wf = n_total - D; train_days / wf_min_days: verwendete Einstellungen.
    """

    n_total: int
    dev_end: int
    dev_start_time: pd.Timestamp
    dev_end_time: pd.Timestamp
    wf_start_time: pd.Timestamp
    wf_end_time: pd.Timestamp
    dev_days: float
    wf_days: float
    n_dev: int
    n_wf: int
    train_days: float = 0.0
    wf_min_days: float = 0.0


def _check_days(value: Any, name: str, allow_zero: bool) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, numbers.Real):
        raise ValueError("split: %s muss eine Zahl sein, nicht %r" % (name, value))
    v = float(value)
    if not math.isfinite(v) or v < 0 or (v == 0 and not allow_zero):
        raise ValueError("split: %s muss eine endliche Zahl %s 0 sein, nicht %r"
                         % (name, ">=" if allow_zero else ">", value))
    return v


def _fmt_t(ts: Any) -> str:
    try:
        return ts.strftime("%Y-%m-%d %H:%M")
    except Exception:  # pragma: no cover - nur bei exotischen Index-Typen
        return str(ts)


def _fmt_days(v: float) -> str:
    return ("%d" % v) if float(v).is_integer() else ("%.1f" % v)


def _times(bars: Any) -> pd.DatetimeIndex:
    idx = pd.DatetimeIndex(bars.df.index)
    if len(idx) and idx.hasnans:
        raise DataError("split: Zeitindex enthaelt ungueltige Zeitangaben (NaT)")
    if len(idx) > 1 and not (idx.is_monotonic_increasing and idx.is_unique):
        raise DataError("split: Zeitindex muss streng aufsteigend sortiert sein (ohne Duplikate)")
    return idx


def split_dev_wf(bars: Any, train_days: float, wf_min_days: float) -> Split:
    """Teilt die Bars in Entwicklungsfenster [0, D) und Walk-forward-Bereich [D, n).

    bars: data.Bars (df mit aufsteigendem UTC-Zeitindex, tf). train_days > 0,
    wf_min_days >= 0 (Tage, int oder float). Definition und Abbruchfaelle siehe
    Modul-Docstring; zu wenig Daten -> InsufficientData, ungueltige Einstellungen ->
    ValueError, unsortierter Index -> DataError. Die Bars werden nicht veraendert.
    """
    train = _check_days(train_days, "train_days", allow_zero=False)
    wf_min = _check_days(wf_min_days, "wf_min_days", allow_zero=True)
    bar = pd.Timedelta(milliseconds=_config.tf_ms(bars.tf))
    times = _times(bars)
    n = len(times)
    if n == 0:
        raise InsufficientData("keine Bars vorhanden (%s)" % getattr(bars, "symbol", "?"))
    t0 = times[0]
    need = "Entwicklungsfenster %s Tage + mindestens %s Tage Walk-forward" % (
        _fmt_days(train), _fmt_days(wf_min))
    span_all = (times[-1] - t0 + bar) / _DAY
    threshold = t0 + pd.Timedelta(days=train)
    D = int(times.searchsorted(threshold, side="left"))
    if D >= n:
        raise InsufficientData(
            "Daten umfassen nur %.1f Tage (%s .. %s UTC, %d Bars), noetig: %s"
            % (span_all, _fmt_t(t0), _fmt_t(times[-1]), n, need))
    if D < 2:
        raise InsufficientData(
            "Entwicklungsfenster hat nur %d Bar (train_days %s zu klein fuer tf %s)"
            % (D, _fmt_days(train), bars.tf))
    dev_days = (times[D - 1] - t0 + bar) / _DAY
    wf_days = (times[-1] - times[D] + bar) / _DAY
    if wf_days < wf_min:
        raise InsufficientData(
            "Walk-forward-Bereich nur %.1f Tage (%s .. %s UTC, %d Bars) < %s Tage Minimum "
            "(Daten %.1f Tage, Entwicklungsfenster %s Tage)"
            % (wf_days, _fmt_t(times[D]), _fmt_t(times[-1]), n - D, _fmt_days(wf_min),
               span_all, _fmt_days(train)))
    return Split(
        n_total=int(n),
        dev_end=D,
        dev_start_time=t0,
        dev_end_time=times[D - 1],
        wf_start_time=times[D],
        wf_end_time=times[-1],
        dev_days=float(dev_days),
        wf_days=float(wf_days),
        n_dev=D,
        n_wf=int(n - D),
        train_days=train,
        wf_min_days=wf_min,
    )


def dev_bars(bars: Any, split: Split) -> Any:
    """NEUES Bars-Objekt nur mit dem Entwicklungsfenster: df.iloc[:D].copy().

    Eigener, leerer Indikator-Cache; symbol, tf und source werden uebernommen,
    meta = {"role": "dev"} (plus die Standardschluessel von Bars). Die Kopie ist tief:
    spaetere Aenderungen an den Original-Bars wirken nicht auf das Ergebnis. Passt der
    Split nicht zu den Bars (andere Laenge oder Zeiten) -> ValueError.
    """
    from .data import Bars  # lazy: data importiert requests-nahe Module

    n = len(bars)
    D = int(split.dev_end)
    if split.n_total != n or not (1 <= D < n):
        raise ValueError("dev_bars: Split (n_total=%d, dev_end=%d) passt nicht zu den Bars (n=%d)"
                         % (split.n_total, D, n))
    times = pd.DatetimeIndex(bars.df.index)
    if times[0] != split.dev_start_time or times[D - 1] != split.dev_end_time \
            or times[D] != split.wf_start_time:
        raise ValueError("dev_bars: Split passt nicht zu den Zeiten der Bars (anderer Datensatz?)")
    df = bars.df.iloc[:D].copy(deep=True)
    return Bars(df, bars.symbol, bars.tf, bars.source, meta={"role": "dev"})
