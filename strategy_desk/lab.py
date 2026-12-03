"""Lab-Backtest (SPEC §3 "Lab-Backtest", Befehl backtest).

Deterministische Equity-Schleife mit Fees, Slippage und Funding fuer EINE
Positionsreihe, so wie ein Mensch einen Backtest liest: Startkapital, Hebel,
Positionsgroesse als Anteil des freien Kapitals, Gesamtreturn, Max-Drawdown,
Win-Rate je geschlossenem Trade, Sharpe, Profit Factor, Anzahl Trades, Fees.

Abgrenzung zu den Research-Kennzahlen:
  * Lab-Kennzahlen (dieses Modul) basieren auf der Equity-Kurve in Geld
    (einfache Returns je Bar, Hebel und Positionsgroesse wirken).
  * Research-Kennzahlen (Gates, engine.py/metrics.py) basieren auf den
    Engine-Log-Returns je Bar (Position in {-1, 0, +1}, ohne Hebel).
Beide nutzen dieselben Kosten-Parameter (EngineConfig) und dieselbe Konvention
"Position pos[t] wird am Close von Bar t entschieden und ausgefuehrt".

Strategien: der Platzhalter `hold` (immer long, ohne Parameter) und die
Templates aus strategy_desk.strategies (ema_cross, donchian, rsi_revert,
zscore_revert, tsmom). Template-Parameter werden ueber Template.check_params
geprueft und mit den Standardwerten vervollstaendigt (resolve_strategy).
Die Positionsreihe wird immer auf der VOLLEN Serie berechnet (Warm-up der
Indikatoren), gehandelt wird nur im Fenster der letzten N Monate.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from . import metrics
from .config import MAX_LAB_MONTHS, Config, EngineConfig, LabConfig
from .net import DataError

__all__ = [
    "PLACEHOLDER_STRATEGIES",
    "PARAMLESS_STRATEGIES",
    "LabResult",
    "hold_positions",
    "get_position_fn",
    "strategy_names",
    "resolve_strategy",
    "parse_params",
    "format_params",
    "window_info",
    "window_slice",
    "lab_backtest",
    "run_backtest",
    "format_result",
]


# ---------------------------------------------------------------------------
# Strategien: Platzhalter hold + Templates (strategy_desk.strategies)
# ---------------------------------------------------------------------------
def hold_positions(bars, params: Optional[Dict[str, Any]] = None) -> np.ndarray:
    """Platzhalter-Strategie `hold`: immer long (+1 an jeder Bar), ignoriert params."""
    return np.ones(len(bars), dtype=np.float64)


# Name -> position_fn(bars, params) -> pos (np.ndarray, Werte in {-1, 0, +1});
# wird vor den Templates gesucht
PLACEHOLDER_STRATEGIES: Dict[str, Callable[..., np.ndarray]] = {"hold": hold_positions}
# Strategien ohne Parameter: --params wird ignoriert (mit Hinweis in der CLI)
PARAMLESS_STRATEGIES = frozenset({"hold"})


def strategy_names() -> List[str]:
    """Alle waehlbaren Strategien: Platzhalter (hold) zuerst, dann die Templates."""
    from . import strategies

    return list(PLACEHOLDER_STRATEGIES) + [n for n in strategies.names() if n not in PLACEHOLDER_STRATEGIES]


def _unknown(name: str) -> ValueError:
    return ValueError("Strategie '%s' unbekannt. Verfuegbar: %s" % (name, ", ".join(strategy_names())))


def get_position_fn(name: str) -> Callable[..., np.ndarray]:
    """Positionsfunktion zum Strategienamen.

    Zuerst die Platzhalter (hold), sonst strategies.get(name).position_fn (prueft
    und vervollstaendigt die Parameter selbst). Unbekannt -> ValueError mit allen
    verfuegbaren Namen.
    """
    fn = PLACEHOLDER_STRATEGIES.get(name)
    if fn is not None:
        return fn
    from . import strategies

    if not isinstance(name, str) or name not in strategies.REGISTRY:
        raise _unknown(name)
    return strategies.get(name).position_fn


def resolve_strategy(
    name: str, params: Optional[Dict[str, Any]] = None
) -> Tuple[Callable[..., np.ndarray], Dict[str, Any], Dict[str, Any]]:
    """(position_fn, benutzte Params, ignorierte Params) zum Strategienamen.

    Platzhalter ohne Parameter (hold): alle Params werden ignoriert. Andere
    Platzhalter bekommen die Params unveraendert. Templates: Template.check_params
    (fehlende -> Standardwerte, unbekannt/ausserhalb des Bereichs/nicht ganzzahlig
    -> ValueError); die benutzten Params sind dann vollstaendig. Unbekannte
    Strategie -> ValueError mit allen verfuegbaren Namen.
    """
    given = dict(params or {})
    fn = get_position_fn(name)
    if name in PLACEHOLDER_STRATEGIES:
        if name in PARAMLESS_STRATEGIES:
            return fn, {}, given
        return fn, given, {}
    from . import strategies

    return fn, strategies.get(name).check_params(given), {}


def _parse_value(raw: str) -> Any:
    """Text -> int (wenn ganzzahlig geschrieben), sonst float, sonst str."""
    text = raw.strip()
    try:
        return int(text)
    except ValueError:
        pass
    try:
        val = float(text)
    except ValueError:
        return text
    if not math.isfinite(val):
        raise ValueError("Parameterwert '%s' ist keine endliche Zahl" % raw)
    return val


def parse_params(items: Optional[Sequence[str]]) -> Dict[str, Any]:
    """--params K=V ... -> dict (Einfuegereihenfolge).

    Werte: int wenn ganzzahlig geschrieben ("20"), sonst float ("2.5", "1e-3"),
    sonst str ("x"). Fehlformat (kein "=", leerer Name, leerer Wert, doppelter
    Name, nan/inf) -> ValueError.
    """
    out: Dict[str, Any] = {}
    for item in items or []:
        text = str(item)
        if "=" not in text:
            raise ValueError("--params erwartet NAME=WERT, nicht '%s'" % text)
        key, raw = text.split("=", 1)
        key = key.strip()
        if not key:
            raise ValueError("--params: leerer Parametername in '%s'" % text)
        if not raw.strip():
            raise ValueError("--params: leerer Wert fuer '%s'" % key)
        if key in out:
            raise ValueError("--params: Parameter '%s' doppelt angegeben" % key)
        out[key] = _parse_value(raw)
    return out


def format_params(params: Optional[Dict[str, Any]]) -> str:
    """dict -> "k=v k=v" (Einfuegereihenfolge, floats als kuerzeste exakte Darstellung)."""
    if not params:
        return "keine"
    parts = []
    for k, v in params.items():
        if isinstance(v, float):
            parts.append("%s=%r" % (k, v))
        else:
            parts.append("%s=%s" % (k, v))
    return " ".join(parts)


# ---------------------------------------------------------------------------
# Fenster
# ---------------------------------------------------------------------------
def window_info(bars, months: int) -> Dict[str, Any]:
    """Backtest-Fenster der letzten `months` Monate.

    Rueckgabe: dict mit start (Index der ersten Bar mit t >= cutoff), end
    (exklusiv, = len(bars)), cutoff (= letzte Bar-Zeit - pd.DateOffset(months)),
    short (Daten kuerzer als das Fenster) und notice (Hinweistext oder None).
    t ist der Bar-Zeitstempel (Oeffnungszeit) aus bars.times.
    Daten kuerzer als das Fenster -> Fenster = alle Daten + Hinweis (kein Abbruch).
    Weniger als 2 Bars (gesamt oder im Fenster) -> DataError. months keine
    ganze Zahl >= 1 -> ValueError.
    """
    if isinstance(months, bool) or not isinstance(months, (int, np.integer)) or int(months) < 1:
        raise ValueError("months muss eine ganze Zahl >= 1 sein, nicht %r" % (months,))
    months = int(months)
    if months > MAX_LAB_MONTHS:
        raise ValueError("months zu gross: %d (hoechstens %d)" % (months, MAX_LAB_MONTHS))
    n = len(bars)
    if n < 2:
        raise DataError("zu wenige Bars fuer einen Backtest: %d (mindestens 2)" % n)
    times = pd.DatetimeIndex(bars.times)
    if not times.is_monotonic_increasing or times.has_duplicates:
        raise DataError("Bar-Zeitstempel nicht streng aufsteigend sortiert")
    cutoff = times[-1] - pd.DateOffset(months=months)
    start = int(times.searchsorted(cutoff, side="left"))
    end = n
    short = bool(times[0] > cutoff)
    if end - start < 2:
        raise DataError(
            "Fenster der letzten %d Monate (ab %s UTC) enthaelt nur %d Bar(s), mindestens 2 noetig"
            % (months, _fmt_time(cutoff), end - start)
        )
    notice = None
    if short:
        notice = "Daten kuerzer als das Fenster (%d Monate): Backtest ueber alle %d Bars ab %s UTC." % (
            months, n, _fmt_time(times[0]),
        )
    return {"start": start, "end": end, "cutoff": cutoff, "short": short, "notice": notice}


def window_slice(bars, months: int) -> Tuple[int, int]:
    """(start_idx, end_idx_exklusiv) des Fensters der letzten `months` Monate (siehe window_info)."""
    w = window_info(bars, months)
    return w["start"], w["end"]


# ---------------------------------------------------------------------------
# Ergebnis
# ---------------------------------------------------------------------------
@dataclass(eq=False)
class LabResult:
    """Ergebnis eines Lab-Backtests (alle Geldbetraege in Kapital-Waehrung).

    Kennzahlen: total_return = final_equity / capital - 1; max_drawdown aus der
    Equity-Kurve inkl. Startkapital (Anteil 0..1); win_rate = Gewinner /
    geschlossene Trades (None ohne geschlossene Trades); sharpe und profit_factor
    ueber metrics auf den einfachen Equity-Returns je Bar (`returns`).
    fees_paid = fee_part + slippage_part (Summe ueber alle Seiten);
    funding_paid netto (positiv = gezahlt, negativ = erhalten).
    equity[i] = Equity am Close der Bar start+i NACH den Trades dieser Bar
    (Laenge n_bars = end - start). returns[i] = equity[i] / equity[i-1] - 1 mit
    equity[-1] := capital (Laenge n_bars; nach Equity 0 -> 0).
    trades: geschlossene Trades (dicts entry_time, exit_time, side, entry_price,
    exit_price, qty, pnl, fees, funding, reason); open_position: am Fensterende
    offene Position (mark-to-market) oder None.
    """

    total_return: float
    max_drawdown: float
    win_rate: Optional[float]
    sharpe: float
    profit_factor: float
    n_closed_trades: int
    fees_paid: float
    fee_part: float
    slippage_part: float
    funding_paid: float
    final_equity: float
    equity: np.ndarray
    trades: List[Dict[str, Any]]
    open_position: Optional[Dict[str, Any]]
    liquidated: bool
    n_bars: int
    start_time: Any
    end_time: Any
    # Zusatzangaben (nicht im Vertrag gefordert, fuer Ausgabe und Tests)
    returns: np.ndarray = field(default_factory=lambda: np.zeros(0))
    capital: float = 0.0
    start_idx: int = 0
    end_idx: int = 0
    n_total_bars: int = 0
    symbol: str = ""
    source: str = ""
    tf: str = ""
    params: Dict[str, Any] = field(default_factory=dict)
    notes: List[str] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Equity-Schleife
# ---------------------------------------------------------------------------
def _validate_positions(pos, n: int) -> np.ndarray:
    """pos -> float64-Array der Laenge n mit Werten in {-1, 0, +1}, sonst ValueError."""
    try:
        arr = np.asarray(pos, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError("Positionsreihe nicht numerisch: %s" % exc)
    if arr.ndim != 1:
        raise ValueError("Positionsreihe muss 1-dimensional sein, nicht %d-dimensional" % arr.ndim)
    if arr.shape[0] != n:
        raise ValueError("Positionsreihe hat Laenge %d, erwartet %d (= Anzahl Bars)" % (arr.shape[0], n))
    ok = (arr == -1.0) | (arr == 0.0) | (arr == 1.0)
    if not bool(np.all(ok)):
        bad = int(np.argmin(ok))
        raise ValueError(
            "Positionsreihe darf nur -1, 0, +1 enthalten (Index %d: %r)" % (bad, float(arr[bad]))
        )
    return arr


def _check_engine_cfg(engine_cfg: EngineConfig, tf: str) -> None:
    """Kosten/Funding muessen endlich sein (gleiche Regel wie engine._cost_and_funding)."""
    for name in ("fee_bp", "slippage_bp", "funding_bp_8h"):
        val = getattr(engine_cfg, name)
        if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(val):
            raise ValueError("engine.%s muss eine endliche Zahl sein, nicht %r" % (name, val))
    if engine_cfg.fee_bp < 0 or engine_cfg.slippage_bp < 0:
        raise ValueError("Fee und Slippage duerfen nicht negativ sein")
    if not math.isfinite(engine_cfg.funding_per_bar(tf)):
        raise ValueError("Funding je Bar muss endlich sein")


def _check_lab_cfg(lab_cfg: LabConfig) -> None:
    for name in ("capital", "leverage", "size_frac"):
        val = getattr(lab_cfg, name)
        if not isinstance(val, (int, float)) or not math.isfinite(val) or val <= 0:
            raise ValueError("lab.%s muss eine endliche Zahl > 0 sein, nicht %r" % (name, val))
    if lab_cfg.size_frac > 1:
        raise ValueError("lab.size_frac muss in (0, 1] liegen, nicht %r" % lab_cfg.size_frac)


class _Book:
    """Kontobuch der Equity-Schleife (eine Position, feste Menge je Trade)."""

    def __init__(self, capital: float, engine_cfg: EngineConfig, funding_per_bar: float):
        self.equity = float(capital)
        self.qty = 0.0            # signiert: > 0 long, < 0 short
        self.side = 0             # -1, 0, +1
        self.trade: Optional[Dict[str, Any]] = None
        self.trades: List[Dict[str, Any]] = []
        self.cps = float(engine_cfg.cost_per_side)
        self.fee_rate = float(engine_cfg.fee_bp) / 1e4
        self.slip_rate = float(engine_cfg.slippage_bp) / 1e4
        self.f = float(funding_per_bar)
        self.fees = 0.0
        self.fee_part = 0.0
        self.slip_part = 0.0
        self.funding = 0.0
        self.liquidated = False

    def _pay_side(self, notional: float) -> float:
        """Kosten einer Seite (Fee + Slippage) auf das gehandelte Notional.

        Es kann nie mehr bezahlt werden, als an Equity vorhanden ist: uebersteigen die
        Kosten die Equity (nur bei extremem Hebel), wird auf die Equity begrenzt und
        fee_part/slippage_part anteilig gekuerzt. So ist fees_paid immer der tatsaechlich
        abgezogene Betrag.
        """
        if not math.isfinite(notional):
            raise ValueError("Notional nicht endlich (%r) - Kapital/Hebel zu gross?" % notional)
        full = self.cps * notional
        cost = min(full, max(self.equity, 0.0))
        scale = cost / full if full > 0.0 else 0.0
        self.fees += cost
        self.fee_part += self.fee_rate * notional * scale
        self.slip_part += self.slip_rate * notional * scale
        self.equity -= cost
        return cost

    def open(self, side: int, price: float, time, notional: float) -> None:
        qty = side * notional / price
        self.qty = qty
        self.side = side
        self.trade = {
            "entry_time": time,
            "side": "long" if side > 0 else "short",
            "entry_price": price,
            "qty": qty,
            "pnl": 0.0,
            "fees": 0.0,
            "funding": 0.0,
        }
        cost = self._pay_side(notional)
        self.trade["fees"] += cost
        self.trade["pnl"] -= cost

    def close(self, price: float, time, reason: str, with_cost: bool = True) -> None:
        tr = self.trade
        if with_cost:
            cost = self._pay_side(abs(self.qty) * price)
            tr["fees"] += cost
            tr["pnl"] -= cost
        self.trades.append({
            "entry_time": tr["entry_time"],
            "exit_time": time,
            "side": tr["side"],
            "entry_price": tr["entry_price"],
            "exit_price": price,
            "qty": tr["qty"],
            "pnl": tr["pnl"],
            "fees": tr["fees"],
            "funding": tr["funding"],
            "reason": reason,
        })
        self.trade = None
        self.qty = 0.0
        self.side = 0

    def carry(self, p0: float, p1: float) -> None:
        """Halten von close[t]=p0 bis close[t+1]=p1: Preis-PnL und Funding auf Notional bei p0."""
        fund = self.side * abs(self.qty) * p0 * self.f
        pnl = self.qty * (p1 - p0)
        self.equity += pnl - fund
        self.funding += fund
        self.trade["funding"] += fund
        self.trade["pnl"] += pnl - fund

    def clamp(self, price: float, time) -> None:
        """Vereinfachte Liquidation: Equity <= 0 -> auf 0 klemmen, Position ohne Kosten schliessen.

        Der Trade-PnL wird auf den tatsaechlich verlorenen Betrag begrenzt (die
        Equity kann nicht unter 0 fallen), damit gilt: capital + Summe Trade-PnL
        (+ PnL der offenen Position) == final_equity. Danach kein Handel mehr.
        """
        if not math.isfinite(self.equity):
            # nie als Liquidation verbuchen: das waere eine erfundene Zahl (SPEC §0)
            raise ValueError("Equity nicht endlich (%r) - Eingaben (Kosten, Kapital, Hebel) pruefen" % self.equity)
        if self.equity > 0.0:
            return
        excess = self.equity  # <= 0
        self.equity = 0.0
        self.liquidated = True
        if self.trade is not None:
            self.trade["pnl"] -= excess
            self.close(price, time, "liquidation", with_cost=False)
        elif self.trades:  # Schlusskosten haben die Equity aufgezehrt
            self.trades[-1]["pnl"] -= excess


def lab_backtest(
    bars,
    pos,
    lab_cfg: LabConfig,
    engine_cfg: EngineConfig,
    start: int = 0,
    end: Optional[int] = None,
) -> LabResult:
    """Equity-Schleife ueber die Bars [start, end) (deterministisch, reine Python-Schleife).

    Konventionen (SPEC §3, wie die Engine):
      * Startequity = lab_cfg.capital. Am Close jeder Bar t in [start, end) wird
        die Position auf pos[t] gesetzt (Preis = close[t]). Positionen VOR start
        zaehlen nicht: am Fensteranfang ist man flat, Einstieg an Bar start,
        falls pos[start] != 0. pos wird auf der vollen Serie erwartet (Laenge n).
      * Positionswechsel am Close t: alte Position schliessen, neue eroeffnen.
        Neue Groesse: Notional = size_frac * equity * leverage (equity nach dem
        Schliessen), Menge qty = Notional / close[t], fest bis zum naechsten
        Wechsel (kein Rebalancing; Short: qty negativ).
      * Kosten je Seite = cost_per_side * gehandeltes Notional (Fee + Slippage;
        Schliessen: |qty_alt| * close[t], Oeffnen: Notional neu). Flip =
        Schliessen + Oeffnen = 2 Seiten. Kosten mindern die Equity sofort.
      * Zwischen close[t] und close[t+1] (nur t < end-1, Position offen):
        PnL = qty * (close[t+1] - close[t]); Funding = side * |qty| * close[t]
        * funding_per_bar(tf) wird abgezogen (Long zahlt, Short erhaelt).
        Nach der letzten Bar gibt es weder Preis-PnL noch Funding.
      * Vereinfachte Liquidation, kein Maintenance-Margin-Modell: faellt die
        Equity auf <= 0 (nach Preisbewegung/Funding oder nach Kosten), wird sie
        auf 0 geklemmt, die Position ohne weitere Kosten geschlossen (Grund
        "liquidation", Preis = aktueller Close) und bis Fensterende nicht mehr
        gehandelt. Zwischen zwei Closes wird nicht geprueft (keine Intrabar-
        Liquidation ueber high/low).
      * Am Fensterende offene Position bleibt offen (mark-to-market zum letzten
        Close, keine Schlusskosten), zaehlt NICHT als geschlossener Trade und
        wird als open_position ausgewiesen.
      * Geschlossener Trade = Eroeffnung bis Schliessen (Wechsel oder
        Liquidation). Trade-PnL = Preis-PnL + Funding waehrend der Haltedauer
        - Kosten der Eroeffnungs- und der Schlussseite. Gewinner: PnL > 0.
        Trade-Zeiten = Bar-Zeitstempel (Oeffnungszeit) der Bar, an deren Close
        ausgefuehrt wurde.
      * Kennzahlen aus der Equity-Kurve: einfache Returns je Bar (inkl.
        Startkapital als erstem Punkt; nach Equity 0 -> 0), Sharpe und Profit
        Factor ueber metrics.sharpe / metrics.profit_factor (pf_cap aus
        engine_cfg), Max-Drawdown direkt aus der Equity-Kurve inkl.
        Startkapital, total_return = final_equity / capital - 1.

    Fehler: pos nicht in {-1, 0, +1}, falsche Laenge, ungueltige start/end oder
    Lab-Einstellungen -> ValueError; weniger als 2 Bars im Fenster oder Preise
    <= 0 / nicht endlich -> DataError.
    """
    close_all = bars.close
    n = len(close_all)
    p = _validate_positions(pos, n)
    _check_lab_cfg(lab_cfg)
    _check_engine_cfg(engine_cfg, bars.tf)
    if end is None:
        end = n
    for name, val in (("start", start), ("end", end)):
        if isinstance(val, bool) or not isinstance(val, (int, np.integer)):
            raise ValueError("%s muss eine ganze Zahl sein, nicht %r" % (name, val))
    start = int(start)
    end = int(end)
    if not 0 <= start < end <= n:
        raise ValueError("ungueltiges Fenster start=%d end=%d bei %d Bars" % (start, end, n))
    m = end - start
    if m < 2:
        raise DataError("Fenster enthaelt nur %d Bar(s), mindestens 2 noetig" % m)
    win = close_all[start:end]
    if not bool(np.all(np.isfinite(win))) or bool(np.any(win <= 0)):
        raise DataError("Schlusskurse im Fenster muessen endlich und > 0 sein")

    capital = float(lab_cfg.capital)
    lev = float(lab_cfg.leverage)
    size = float(lab_cfg.size_frac)
    times = bars.times
    closes = [float(x) for x in win]
    sides = [int(x) for x in p[start:end]]
    book = _Book(capital, engine_cfg, engine_cfg.funding_per_bar(bars.tf))
    eq = np.empty(m, dtype=np.float64)

    for i in range(m):
        price = closes[i]
        if not book.liquidated:
            target = sides[i]
            if target != book.side:
                t_now = times[start + i]  # Zeitstempel nur bei Trades holen (schneller)
                if book.side != 0:
                    book.close(price, t_now, "flip" if target == -book.side else "signal")
                    book.clamp(price, t_now)
                if target != 0 and not book.liquidated:
                    book.open(target, price, t_now, size * book.equity * lev)
                    book.clamp(price, t_now)
        eq[i] = book.equity
        if i < m - 1 and book.side != 0:
            nxt = closes[i + 1]
            book.carry(price, nxt)
            book.clamp(nxt, times[start + i + 1])

    open_position = None
    if book.trade is not None:
        tr = book.trade
        mark = closes[-1]
        open_position = {
            "side": tr["side"],
            "entry_time": tr["entry_time"],
            "entry_price": tr["entry_price"],
            "qty": tr["qty"],
            "mark_price": mark,
            "notional": abs(tr["qty"]) * mark,
            "pnl": tr["pnl"],
            "fees": tr["fees"],
            "funding": tr["funding"],
        }

    # Equity-Kurve inkl. Startkapital -> einfache Returns und Max-Drawdown
    curve = np.empty(m + 1, dtype=np.float64)
    curve[0] = capital
    curve[1:] = eq
    prev = curve[:-1]
    ratio = np.zeros(m, dtype=np.float64)
    np.divide(curve[1:], prev, out=ratio, where=prev > 0.0)
    returns = np.where(prev > 0.0, ratio - 1.0, 0.0)
    peak = np.maximum.accumulate(curve)  # >= capital > 0
    max_dd = float(np.max(1.0 - curve / peak))

    trades = book.trades
    n_closed = len(trades)
    win_rate = (sum(1 for tr in trades if tr["pnl"] > 0.0) / n_closed) if n_closed else None
    final_equity = float(eq[-1])

    return LabResult(
        total_return=final_equity / capital - 1.0,
        max_drawdown=max(max_dd, 0.0),
        win_rate=win_rate,
        sharpe=float(metrics.sharpe(returns, bars.bars_per_year)),
        profit_factor=float(metrics.profit_factor(returns, engine_cfg.pf_cap)),
        n_closed_trades=n_closed,
        fees_paid=book.fees,
        fee_part=book.fee_part,
        slippage_part=book.slip_part,
        funding_paid=book.funding,
        final_equity=final_equity,
        equity=eq,
        trades=trades,
        open_position=open_position,
        liquidated=book.liquidated,
        n_bars=m,
        start_time=times[start],
        end_time=times[end - 1],
        returns=returns,
        capital=capital,
        start_idx=start,
        end_idx=end,
        n_total_bars=n,
        symbol=str(getattr(bars, "symbol", "")),
        source=str(getattr(bars, "source", "")),
        tf=str(getattr(bars, "tf", "")),
    )


# ---------------------------------------------------------------------------
# Ablauf + Ausgabe
# ---------------------------------------------------------------------------
def run_backtest(
    symbol: str,
    cfg: Config,
    params: Optional[Dict[str, Any]] = None,
    bars=None,
) -> Tuple[LabResult, Any, Dict[str, Any]]:
    """Kompletter Lab-Backtest fuer ein Symbol: (LabResult, Bars, info).

    Ablauf: Strategie und Params pruefen (resolve_strategy: unbekannte Strategie
    oder ungueltige Template-Params -> ValueError, vor dem Laden), Bars laden via
    data.load_bars (falls bars None; fehlende Daten -> DataError), Positionen
    auf der VOLLEN Serie berechnen, Fenster der letzten cfg.lab.months Monate
    bestimmen, lab_backtest nur ueber das Fenster. Strategien ohne Parameter
    (hold) ignorieren params (info["ignored_params"]); bei Templates stehen in
    res.params / info["params"] die vollstaendigen Params (inkl. Standardwerte).
    res.notes enthaelt Hinweise (Daten-Hinweis der Quelle, Fenster kuerzer).
    """
    name = cfg.lab.strategy
    fn, used, ignored = resolve_strategy(name, params)
    if bars is None:
        from . import data, registry

        registry.require_tradable(symbol, cfg)  # SPEC §2; fehlt -> DataError
        bars = data.load_bars(symbol, cfg)
    pos = fn(bars, used)
    w = window_info(bars, cfg.lab.months)
    res = lab_backtest(bars, pos, cfg.lab, cfg.engine, w["start"], w["end"])
    notes: List[str] = []
    meta = getattr(bars, "meta", None) or {}
    if meta.get("notice"):
        notes.append(str(meta["notice"]))
    if w["notice"]:
        notes.append(w["notice"])
    res.params = used
    res.notes = notes
    info = {
        "strategy": name,
        "params": used,
        "ignored_params": ignored,
        "start_idx": w["start"],
        "end_idx": w["end"],
        "cutoff": w["cutoff"],
        "window_short": w["short"],
        "notes": list(notes),
    }
    return res, bars, info


def _fmt_time(ts) -> str:
    try:
        return ts.strftime("%Y-%m-%d %H:%M")
    except Exception:
        return str(ts)


def _num(value: float, fmt: str = "%.2f") -> str:
    """Feste Zahlenformatierung; "-0.00" wird zu "0.00" (deterministisch, ohne Minus-Null)."""
    text = fmt % value
    if text.startswith("-") and not any(ch in "123456789" for ch in text):
        text = text[1:]
    return text


def _pct(value: float) -> str:
    return "%s %%" % _num(value * 100.0)


def format_result(res: LabResult, symbol: str, cfg: Config) -> str:
    """Lesbarer Text eines Lab-Backtests (nur ASCII, feste Formatierung, deterministisch).

    Kopf (Symbol, Quelle, tf, Strategie, Params, Fenster, Bars, Kapital, Hebel,
    Groesse, Kosten) und die 7 Kennzahlen in fester Reihenfolge: Gesamtreturn,
    Max-Drawdown, Win-Rate, Sharpe, Profit Factor, geschlossene Trades, gezahlte
    Fees; danach Funding, Endequity, offene Position, Liquidation, Hinweise.
    """
    eng = cfg.engine
    lab_cfg = cfg.lab
    w = 20
    row = lambda label, value: "%-*s %s" % (w, label, value)  # noqa: E731
    lines = ["=== Lab-Backtest %s ===" % symbol]
    lines.append(row("Quelle", res.source or cfg.data.source))
    lines.append(row("Timeframe", res.tf or cfg.data.tf))
    lines.append(row("Strategie", lab_cfg.strategy))
    lines.append(row("Params", format_params(res.params)))
    lines.append(row("Fenster", "%s -> %s UTC (Bar-Start, letzte %d Monate)" % (
        _fmt_time(res.start_time), _fmt_time(res.end_time), lab_cfg.months)))
    lines.append(row("Bars", "%d im Fenster (%d gesamt, Positionen auf der vollen Serie)" % (
        res.n_bars, res.n_total_bars)))
    lines.append(row("Kapital", _num(res.capital or lab_cfg.capital)))
    lines.append(row("Hebel", "%sx" % _num(lab_cfg.leverage)))
    lines.append(row("Groesse", "%s des freien Kapitals je Position" % _pct(lab_cfg.size_frac)))
    lines.append(row("Kosten", "%s bp je Seite (Fee %s + Slippage %s), Funding %s bp je 8h" % (
        _num(eng.fee_bp + eng.slippage_bp), _num(eng.fee_bp), _num(eng.slippage_bp),
        _num(eng.funding_bp_8h))))

    lines.append("--- Kennzahlen (Equity-Kurve, einfache Returns je Bar) ---")
    lines.append(row("Gesamtreturn", _pct(res.total_return)))
    lines.append(row("Max-Drawdown", _pct(res.max_drawdown)))
    if res.win_rate is None:
        win = "n/a (keine geschlossenen Trades)"
    else:
        winners = sum(1 for tr in res.trades if tr["pnl"] > 0.0)
        win = "%s (%d von %d)" % (_pct(res.win_rate), winners, res.n_closed_trades)
    lines.append(row("Win-Rate", win))
    lines.append(row("Sharpe", _num(res.sharpe)))
    pf = _num(res.profit_factor)
    if res.profit_factor >= eng.pf_cap:
        pf += " (Deckel %s)" % _num(eng.pf_cap, "%g")
    lines.append(row("Profit Factor", pf))
    lines.append(row("Geschlossene Trades", "%d" % res.n_closed_trades))
    lines.append(row("Gezahlte Fees", "%s (Fee %s + Slippage %s)" % (
        _num(res.fees_paid), _num(res.fee_part), _num(res.slippage_part))))

    lines.append("--- Weitere Angaben ---")
    lines.append(row("Funding netto", "%s (positiv = gezahlt, negativ = erhalten)" % _num(res.funding_paid)))
    lines.append(row("Endequity", _num(res.final_equity)))
    op = res.open_position
    if op is None:
        lines.append(row("Offene Position", "keine"))
    else:
        lines.append(row("Offene Position", "%s seit %s, Einstieg %s, Menge %s, PnL %s (nicht geschlossen)" % (
            op["side"], _fmt_time(op["entry_time"]), _num(op["entry_price"], "%.8g"),
            _num(abs(op["qty"]), "%.6g"), _num(op["pnl"]))))
    if res.liquidated:
        when = res.trades[-1]["exit_time"] if res.trades else res.end_time
        liq = "ja, %s (Equity auf 0 geklemmt; vereinfachte Liquidation)" % _fmt_time(when)
    else:
        liq = "nein"
    lines.append(row("Liquidation", liq))
    for note in res.notes:
        lines.append("Hinweis: %s" % note)
    text = "\n".join(lines)
    return text.encode("ascii", "replace").decode("ascii")
