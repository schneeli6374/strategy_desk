"""Woechentlicher Re-Check aktiver Strategien (Befehl recheck, SPEC §9, Phase 7b).

Fuer jede AKTIVE Strategie aus state/desk.json (Stufe paper, match, live_small, full) oder
nur fuer eine per ID gewaehlte:
  1. Bars auf dem neuesten Stand laden (bars_provider; Standard wie paper-tick:
     data.load_bars mit Quelle/tf des Eintrags und cache_hours=0).
  2. Datenaufteilung split.split_dev_wf(cfg.train_days, cfg.gates.wf_min_days) - dieselbe
     wie in research/nightly.
  3. Gate 3 (walkforward.gate3) und - nur wenn Gate 3 besteht - Gate 4 (gates.gate4 mit
     real_value = Gate-3-WF-Wert), dieselben Funktionen und dieselbe Config wie in
     gates.run_gates. Template = Basis-Template mit idea.axes als Teil-Gitter (wie
     ideas.idea_template / paper-tick), sonst volles Gitter. Gate 1+2 laufen nicht.
  4. Ergebnis in desk-Eintrag "last_recheck" = {"utc", "passed", "status", "reason",
     "g3": {pf, sharpe, total_return, profitable_folds_frac} | None,
     "g4": {p_value, alpha, n_perm, n_perm_done} | None, "spec_warnings": [...]}.
     status: "bestanden" | "durchgefallen" | "insufficient_data" | "fehler"; passed ist
     True/False, bei insufficient_data/fehler None (kein Urteil, nie Zahlen erfinden).

Stufenregeln (nur nach UNTEN, nie nach oben):
  * Gate 3 oder 4 durchgefallen -> Stufe "lab" ("zurueck ins Labor", Grund mit Zahlen).
  * Eintrag mit paper_stopped (Drift-Kill) -> Stufe "lab" ("Drift-Kill: zurueck ins
    Labor"), auch wenn die Gates bestehen; das Gate-Ergebnis steht trotzdem in
    last_recheck. Diese Herabstufung braucht keine neuen Zahlen und gilt daher auch,
    wenn die Daten fehlen (konservativ).
  * insufficient_data / Daten- oder Rechenfehler -> keine Stufenaenderung aus den Gates,
    last_recheck mit Grund, Exit-Code 1.
  * Bestanden -> Stufe bleibt.
  * Nicht SPEC-konforme Gate-3/4-Einstellungen (config.spec_warnings_g4) -> Herabstufungen
    trotzdem (konservativ), Warnung im Ergebnis und in last_recheck. (config.spec_warnings
    betrifft nur Gate 2, das hier nicht laeuft.)
  * KILL aktiv -> recheck laeuft trotzdem (aendert Stufen nur nach unten), Hinweis.
Jede Aenderung: history-Eintrag {"utc", "from", "to", "reason", "by": "recheck"} und
stage_since_utc = utc.

OOS-Nutzungszaehler (SPEC §13): recheck zaehlt NICHT. Der Zaehler schuetzt vor dem
Auswaehlen vieler neuer Ideen anhand desselben "ungesehenen" Jahres (Multiple Testing).
recheck erzeugt keine Idee und waehlt nichts aus - er bewertet nur bereits bestaetigte
Strategien erneut und kann sie ausschliesslich herabstufen. Eine Herabstufung ist
konservativ und kann keinen ueberangepassten Gewinner erzeugen; befoerdert wird nur durch
promote, und lab -> paper verlangt eine neue Bestaetigung durch nightly (die zaehlt).

Schreiben: nach JEDER Strategie wird der Stand frisch gelesen (paper.load_state, wendet
ein offenes paper-tick-Journal an) und desk.json atomar ueber nightly.save_desk
geschrieben. So gehen lange Gate-4-Rechnungen bei Abbruch nicht verloren, und
Aenderungen eines zwischenzeitlichen paper-tick (z. B. Drift-Kill) werden nicht
ueberschrieben.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Callable, Dict, List, Mapping, Optional

from .net import DataError

ACTIVE_STAGES = ("paper", "match", "live_small", "full")
STAGE_LAB = "lab"
STAGE_RETIRED = "retired"
BY = "recheck"
DRIFT_REASON = "Drift-Kill: zurueck ins Labor"

STATUS_PASSED = "bestanden"
STATUS_FAILED = "durchgefallen"
STATUS_INSUFFICIENT = "insufficient_data"
STATUS_ERROR = "fehler"

LogFn = Callable[[str], None]
BarsProvider = Callable[[Mapping[str, Any], Any], Any]


@dataclass
class RecheckItem:
    """Ergebnis je Strategie.

    status: bestanden/durchgefallen/insufficient_data/fehler; passed: True/False/None;
    stage_before/stage_after: Stufe vor/nach dem Schreiben (gleich = keine Aenderung);
    last_recheck: der geschriebene Eintrag; grid: Gitter-Beschreibung; notes: Hinweise.
    """

    sid: str
    stage_before: str
    stage_after: str
    status: str
    passed: Optional[bool]
    reason: str
    last_recheck: Dict[str, Any] = field(default_factory=dict)
    grid: str = ""
    seconds: float = 0.0
    written: bool = False
    notes: List[str] = field(default_factory=list)

    @property
    def demoted(self) -> bool:
        return self.stage_after != self.stage_before


@dataclass
class RecheckResult:
    """Ergebnis von run_recheck. exit_code 0 = alles gerechnet und geschrieben (auch bei
    Herabstufungen), 1 = Daten-/Schreibfehler, insufficient_data oder unbekannte ID."""

    now_utc: str
    items: List[RecheckItem] = field(default_factory=list)
    errors: List[str] = field(default_factory=list)
    notes: List[str] = field(default_factory=list)
    spec_warnings: List[str] = field(default_factory=list)
    kill: bool = False
    seconds: float = 0.0
    exit_code: int = 0


def _iso(now: datetime) -> str:
    if now.tzinfo is None:
        now = now.replace(tzinfo=timezone.utc)
    return now.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _ascii(text: Any) -> str:
    from .nightly import _ascii as a

    return a(text)


def _exc_text(exc: BaseException) -> str:
    return _ascii("%s: %s" % (type(exc).__name__, exc))


def _num(v: Any) -> Optional[float]:
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return f if f == f and f not in (float("inf"), float("-inf")) else None


def _g3_dict(g3: Any) -> Dict[str, Any]:
    m = dict(getattr(g3, "metrics", None) or {})
    return {k: _num(m.get(k)) for k in ("pf", "sharpe", "total_return", "profitable_folds_frac")}


def _g4_dict(g4: Any) -> Dict[str, Any]:
    m = dict(getattr(g4, "metrics", None) or {})
    p = getattr(g4, "p_value", None)
    return {"p_value": _num(p if p is not None else m.get("p_value")), "alpha": _num(m.get("alpha")),
            "n_perm": int(getattr(g4, "n_perm", 0) or 0), "n_perm_done": int(getattr(g4, "n_perm_done", 0) or 0)}


def _fmt(v: Any, fmt: str = "%.2f") -> str:
    return "n/a" if v is None else fmt % v


def _g3_text(d: Mapping[str, Any]) -> str:
    tr, fr = d.get("total_return"), d.get("profitable_folds_frac")
    return "PF %s, Sharpe %s, Return %s %%, profitable Folds %s %%" % (
        _fmt(d.get("pf")), _fmt(d.get("sharpe")), _fmt(None if tr is None else tr * 100),
        _fmt(None if fr is None else fr * 100, "%.0f"))


def _g4_text(d: Mapping[str, Any]) -> str:
    return "p %s (alpha %s, %d/%d Permutationen)" % (
        _fmt(d.get("p_value"), "%.4f"), _fmt(d.get("alpha"), "%g"), d.get("n_perm_done", 0), d.get("n_perm", 0))


# ---------------------------------------------------------------------------
# Rechnung je Strategie (schreibt nichts)
# ---------------------------------------------------------------------------
def _evaluate(st: Mapping[str, Any], cfg: Any, provider: BarsProvider, progress: Any,
              say: LogFn) -> Dict[str, Any]:
    """Gate 3 (+ 4) fuer einen Eintrag. Rueckgabe: {status, passed, reason, g3, g4, grid}."""
    from . import gates, strategies, walkforward
    from .nightly import base_template
    from .paper import _grid_template
    from .split import InsufficientData, split_dev_wf

    out: Dict[str, Any] = {"status": STATUS_ERROR, "passed": None, "reason": "", "g3": None, "g4": None,
                           "grid": ""}
    try:
        tpl = strategies.get(base_template(str(st.get("template"))))
        tpl, out["grid"] = _grid_template(tpl, st)
        bars = provider(st, cfg)
        if bars is None or not hasattr(bars, "df"):
            raise DataError("bars_provider lieferte keine Bars")
        tf = st.get("tf")
        if tf and str(getattr(bars, "tf", tf)) != str(tf):
            raise DataError("Bars haben Timeframe %s, die Strategie %s" % (bars.tf, tf))
        idx = bars.df.index
        say("  %d Bars (%s -> %s), %s" % (len(bars), idx[0] if len(idx) else "-",
                                          idx[-1] if len(idx) else "-", out["grid"]))
        split = split_dev_wf(bars, cfg.train_days, cfg.gates.wf_min_days)
        say("  Gate 3 (Walk-forward) auf %d Walk-forward-Bars ..." % split.n_wf)
        g3 = walkforward.gate3(bars, split, tpl, cfg)
        out["g3"] = _g3_dict(g3)
        say("  Gate 3: %s - %s" % ("bestanden" if g3.passed else "DURCHGEFALLEN", _g3_text(out["g3"])))
        if not g3.passed:
            out.update(status=STATUS_FAILED, passed=False,
                       reason=_ascii("Gate 3 (Walk-forward) durchgefallen: %s (%s)"
                                     % (g3.reason, _g3_text(out["g3"]))))
            return out
        if g3.wf is None:
            raise RuntimeError("Gate 3 lieferte kein Walk-forward-Ergebnis (wf fehlt)")
        say("  Gate 4 (Walk-forward-Permutation, %d Permutationen) ..." % int(cfg.perm4))
        g4 = gates.gate4(bars, split, tpl, cfg, real_value=g3.wf.value, progress=progress)
        out["g4"] = _g4_dict(g4)
        say("  Gate 4: %s - %s" % ("bestanden" if g4.passed else "DURCHGEFALLEN", _g4_text(out["g4"])))
        if not g4.passed:
            out.update(status=STATUS_FAILED, passed=False,
                       reason=_ascii("Gate 4 (Walk-forward-Permutation) durchgefallen: %s" % g4.reason))
            return out
        out.update(status=STATUS_PASSED, passed=True,
                   reason="Gate 3+4 bestanden (%s; %s)" % (_g3_text(out["g3"]), _g4_text(out["g4"])))
    except InsufficientData as exc:
        text = str(exc)  # Meldung beginnt normalerweise schon mit "insufficient_data:"
        if not text.startswith(STATUS_INSUFFICIENT):
            text = "%s: %s" % (STATUS_INSUFFICIENT, text)
        out.update(status=STATUS_INSUFFICIENT, passed=None, reason=_ascii(text))
    except (KeyboardInterrupt, SystemExit):
        raise
    except Exception as exc:  # Daten-/Rechenfehler: keine Stufenaenderung aus den Gates
        out.update(status=STATUS_ERROR, passed=None, reason="fehler: " + _exc_text(exc))
    return out


# ---------------------------------------------------------------------------
# Anwenden + Schreiben
# ---------------------------------------------------------------------------
def _apply(cfg: Any, sid: str, ev: Mapping[str, Any], warn: List[str], ts: str,
           item: RecheckItem) -> None:
    """Frisch lesen (paper.load_state), last_recheck + ggf. Herabstufung, atomar schreiben."""
    from . import paper
    from .nightly import save_desk

    desk = paper.load_state(cfg)["desk"]
    st = desk.get("strategies", {}).get(sid)
    if not isinstance(st, dict):
        item.notes.append("Eintrag inzwischen aus desk.json entfernt - nichts geschrieben")
        item.stage_after = item.stage_before
        return
    stage = str(st.get("stage"))
    item.stage_before = stage
    st["last_recheck"] = {"utc": ts, "passed": ev["passed"], "status": ev["status"], "reason": ev["reason"],
                          "g3": ev["g3"], "g4": ev["g4"], "spec_warnings": list(warn)}
    item.last_recheck = st["last_recheck"]
    new_stage, why = stage, ""
    if stage in ACTIVE_STAGES:
        stop = st.get("paper_stopped")
        if stop:
            detail = str(stop.get("reason") or "") if isinstance(stop, Mapping) else str(stop)
            why = DRIFT_REASON + (" (%s)" % _ascii(detail) if detail else "")
            if ev["status"] == STATUS_FAILED:
                why += "; ausserdem " + ev["reason"]
            new_stage = STAGE_LAB
        elif ev["status"] == STATUS_FAILED:
            why = "recheck: %s - zurueck ins Labor" % ev["reason"]
            new_stage = STAGE_LAB
    elif stage != STAGE_LAB:
        item.notes.append("Stufe %s ist nicht aktiv - nur last_recheck aktualisiert" % stage)
    if new_stage != stage:
        if warn:
            why += " [nicht SPEC-konform: %s]" % "; ".join(warn)
        st["stage"] = new_stage
        st["stage_since_utc"] = ts
        st.setdefault("history", []).append({"utc": ts, "from": stage, "to": new_stage, "reason": why, "by": BY})
    desk["updated_utc"] = ts
    save_desk(cfg, desk)
    item.stage_after = new_stage
    item.written = True
    if why:
        item.notes.append("%s -> %s: %s" % (stage, new_stage, why))


def run_recheck(cfg: Any, strategy: Optional[str] = None, *, bars_provider: Optional[BarsProvider] = None,
                now: Optional[datetime] = None, log: Optional[LogFn] = None, progress: Any = None) -> RecheckResult:
    """Re-Check (Ablauf und Regeln: Modul-Docstring). Gibt immer ein RecheckResult zurueck.

    strategy: exakte Strategie-ID (kein Praefix-Match) oder None = alle aktiven.
    bars_provider(strategy_dict, cfg) -> Bars (Standard wie paper-tick, cache_hours=0).
    now: Zeitstempel fuer last_recheck/history (Standard: UTC jetzt). log: Fortschritt
    (Standard: still). progress: an gates.gate4 (None = Standard auf stderr, False = aus).
    """
    from . import paper, risk
    from .config import spec_warnings_g4

    t_start = time.perf_counter()
    now = now or datetime.now(timezone.utc)
    ts = _iso(now)
    say = log or (lambda _m: None)
    res = RecheckResult(now_utc=ts)

    def fail(text: str) -> RecheckResult:
        res.errors.append(_ascii(text))
        res.exit_code = 1
        res.seconds = time.perf_counter() - t_start
        return res

    try:
        desk = paper.load_state(cfg)["desk"]
    except (DataError, ValueError, OSError) as exc:
        return fail("Stand nicht lesbar: " + _exc_text(exc))
    all_st: Dict[str, Any] = desk.get("strategies", {})
    if strategy is not None:
        sid = str(strategy)
        if sid not in all_st:
            ids = ", ".join(sorted(all_st)) or "keine"
            return fail("unbekannte Strategie-ID %r (exakte ID noetig; vorhanden: %s; IDs per 'status' anzeigen)"
                        % (sid, ids))
        if all_st[sid].get("stage") not in ACTIVE_STAGES:
            return fail("Strategie %s hat Stufe %s - recheck prueft nur aktive Strategien (%s)"
                        % (sid, all_st[sid].get("stage"), "/".join(ACTIVE_STAGES)))
        todo = [sid]
    else:
        todo = sorted(s for s, st in all_st.items() if st.get("stage") in ACTIVE_STAGES)

    res.kill = bool(risk.kill_active(cfg))
    if res.kill:
        res.notes.append("KILL aktiv - recheck laeuft trotzdem (aendert Stufen nur nach unten)")
    res.spec_warnings = [_ascii(w) for w in spec_warnings_g4(cfg)]
    if res.spec_warnings:
        res.notes.append("ACHTUNG nicht SPEC-konform (Gate 3/4): %s - Herabstufungen gelten trotzdem"
                         % "; ".join(res.spec_warnings))
    for n in res.notes:
        say(n)
    if not todo:
        res.notes.append("keine aktiven Strategien in desk.json (Stufen %s) - nichts zu pruefen"
                         % "/".join(ACTIVE_STAGES))
        res.seconds = time.perf_counter() - t_start
        return res

    provider = bars_provider or paper._default_provider(int(now.timestamp() * 1000))
    say("recheck %s: %d Strategie(n), Gate 3 + Gate 4, train_days %d, wf_min_days %g, perm4 %d"
        % (ts, len(todo), int(cfg.train_days), float(cfg.gates.wf_min_days), int(cfg.perm4)))
    for i, sid in enumerate(todo):
        st = all_st[sid]
        say("[%d/%d] %s (Stufe %s)" % (i + 1, len(todo), _ascii(sid), st.get("stage")))
        t0 = time.perf_counter()
        ev = _evaluate(st, cfg, provider, progress, say)
        item = RecheckItem(sid=sid, stage_before=str(st.get("stage")), stage_after=str(st.get("stage")),
                           status=ev["status"], passed=ev["passed"], reason=ev["reason"], grid=ev["grid"])
        try:
            _apply(cfg, sid, ev, res.spec_warnings, ts, item)
        except (DataError, ValueError, OSError) as exc:
            res.errors.append("%s: desk.json nicht geschrieben: %s" % (_ascii(sid), _exc_text(exc)))
        if ev["status"] in (STATUS_INSUFFICIENT, STATUS_ERROR):
            res.errors.append("%s: %s" % (_ascii(sid), ev["reason"]))
        item.seconds = time.perf_counter() - t0
        say("  -> %s%s (%.1f s)" % (ev["status"], (", Stufe %s -> %s" % (item.stage_before, item.stage_after))
                                    if item.demoted else "", item.seconds))
        for n in item.notes:
            say("  " + _ascii(n))
        res.items.append(item)
    res.exit_code = 1 if res.errors else 0
    res.seconds = time.perf_counter() - t_start
    return res


def format_recheck(res: RecheckResult) -> str:
    """ASCII-Zusammenfassung: je Strategie Ergebnis, Stufe, Grund; Hinweise, Fehler, Exit-Code."""
    lines = ["Re-Check %s: %d Strategie(n) geprueft, %d herabgestuft, %d Fehler (%.1f s)"
             % (res.now_utc, len(res.items), sum(1 for it in res.items if it.demoted),
                len(res.errors), res.seconds)]
    for it in res.items:
        stage = it.stage_before if not it.demoted else "%s -> %s" % (it.stage_before, it.stage_after)
        lines.append("  %-16s %-18s %s" % (it.status, stage, _ascii(it.sid)))
        lines.append("      %s" % _ascii(it.reason))
        for n in it.notes:
            if not n.startswith(it.stage_before + " -> "):
                lines.append("      Hinweis: %s" % _ascii(n))
    for n in res.notes:
        lines.append("Hinweis: %s" % _ascii(n))
    for e in res.errors:
        lines.append("FEHLER: %s" % _ascii(e))
    lines.append("Recheck zaehlt nicht im OOS-Nutzungszaehler (nur konservative Herabstufung, keine neue Idee).")
    lines.append("Exit-Code %d" % res.exit_code)
    return "\n".join(lines)
