"""status (SPEC 9): Tabelle aller Strategien mit Stufe, Tagen in der Stufe, Paper-PF/-Return, Drift-z.

Nur lesend - mit einer Ausnahme: zuerst wird paper.load_state(cfg) aufgerufen. Liegt noch ein
offenes Commit-Journal eines abgebrochenen paper-tick vor (state/paper/journal.json), wendet
load_state es vollstaendig an und loescht es (sonst wuerde status einen halben Stand zeigen).
Darueber hinaus schreibt status nichts.

Kennzahlen je Strategie (Vertrag Phase 7b):
- Tage in Stufe: ganze Tage seit stage_since_utc (fehlt/ungueltig -> n/a).
- Paper-PF: metrics.profit_factor auf den Paper-Einheits-Returns (unit_returns) des Ledgers
  (gedeckelt bei 20); n/a ohne Ledger oder ohne Returns.
- Paper-Return: (realized_pnl + unrealisierte PnL zum last_price) / Kapital in %; n/a ohne
  Ledger. Kapital = capital aus portfolio.json (dasselbe, mit dem paper-tick bucht), sonst
  cfg.paper.capital.
- Drift-z: drift.drift_z(unit_returns, wf.mean, wf.std); n/a wenn nicht berechenbar; bei
  n < cfg.paper.drift_min_bars wird der Wert mit "(n<MIN)" markiert (nur Information).
- Letzter Recheck: Datum + bestanden/durchgefallen/Fehler oder "nie"; "*" = faellig (aktive
  Stufe und letzter Recheck aelter als cfg.promo.recheck_days oder nie).
- Status: aktiv / gestoppt (Drift-Kill: Grund) / lab / retired.
Es werden nie Zahlen erfunden: fehlt eine Grundlage, steht n/a da. Alle Texte ASCII.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, List, Mapping, Optional

from . import drift, metrics, paper, risk
__all__ = ["StatusRow", "StatusResult", "collect_status", "format_status", "STAGE_ORDER"]

STAGE_ORDER = ("lab", "paper", "match", "live_small", "full", "retired")
NA = "n/a"
ID_WIDTH = 20
_ISO_FMT = "%Y-%m-%dT%H:%M:%SZ"
# (Kopf, Breite, rechtsbuendig); Status ist die letzte Spalte und wird nicht aufgefuellt
_COLS = (("Nr", 3, True), ("ID", ID_WIDTH, False), ("Stufe", 10, False), ("Tage in Stufe", 13, True),
         ("Paper-PF", 8, True), ("Paper-Return", 12, True), ("Drift-z", 12, True),
         ("Letzter Recheck", 26, False), ("Status", 0, False))


def _ascii(text: Any) -> str:
    s = str(text)
    if s.isascii():
        return s
    from .cli import to_ascii

    return to_ascii(s)


def _parse_utc(value: Any) -> Optional[datetime]:
    """ISO-UTC 'YYYY-MM-DDTHH:MM:SSZ' -> aware datetime; sonst None (nie raten)."""
    if not isinstance(value, str):
        return None
    try:
        return datetime.strptime(value, _ISO_FMT).replace(tzinfo=timezone.utc)
    except ValueError:
        return None


def _now(now: Optional[datetime]) -> datetime:
    if now is None:
        return datetime.now(timezone.utc).replace(microsecond=0)
    if now.tzinfo is None:
        return now.replace(tzinfo=timezone.utc)
    return now.astimezone(timezone.utc)


def _finite(v: Any) -> Optional[float]:
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        return None
    f = float(v)
    return f if math.isfinite(f) else None


@dataclass
class StatusRow:
    """Eine Tabellenzeile; Zahlen None = n/a."""

    sid: str
    stage: str
    days_in_stage: Optional[int]
    has_ledger: bool
    paper_pf: Optional[float]
    paper_return_pct: Optional[float]
    drift_z: Optional[float]
    n_returns: int
    recheck_utc: Optional[str]
    recheck_passed: Optional[bool]
    recheck_due: bool
    status: str
    stop_reason: Optional[str] = None


@dataclass
class StatusResult:
    """Ergebnis von collect_status (exit_code 0; Lesefehler werfen DataError)."""

    now_utc: str
    capital: float
    equity: float
    n_ledgers: int
    kill: bool
    kill_info: str
    day_lock: bool
    day_lock_info: str
    open_positions: int
    max_open: int
    last_tick_utc: Optional[str]
    drift_min_bars: int
    recheck_days: int
    rows: List[StatusRow] = field(default_factory=list)
    notes: List[str] = field(default_factory=list)
    exit_code: int = 0


def _kill_info(cfg: Any) -> str:
    """Inhalt von state/KILL (JSON {"utc","reason"}) kurz beschreiben; unlesbar -> leer."""
    try:
        d = json.loads(risk.kill_path(cfg).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return ""
    if not isinstance(d, dict):
        return ""
    parts = []
    if isinstance(d.get("utc"), str):
        parts.append("seit %s" % d["utc"])
    if isinstance(d.get("reason"), str) and d["reason"]:
        parts.append("Grund: %s" % d["reason"])
    return _ascii(", ".join(parts))


def _sort_key(sid: str, stage: str) -> Any:
    rank = STAGE_ORDER.index(stage) if stage in STAGE_ORDER else len(STAGE_ORDER)
    return (rank, stage if rank == len(STAGE_ORDER) else "", sid)


def _row(cfg: Any, sid: str, st: Mapping[str, Any], led: Optional[Mapping[str, Any]], capital: float,
         now: datetime) -> StatusRow:
    stage = str(st.get("stage"))
    since = _parse_utc(st.get("stage_since_utc"))
    days = int((now - since).total_seconds() // 86400) if since is not None and since <= now else None

    pf = ret = z = None
    n = 0
    if led is not None:
        r = drift.returns_values(led.get("unit_returns") or [])
        n = int(r.shape[0])
        if n:
            pf = _finite(float(metrics.profit_factor(r)))
        ret = (float(led["realized_pnl"]) + paper.unrealized_pnl(led)) / capital * 100.0
        wf = st.get("wf") if isinstance(st.get("wf"), Mapping) else {}
        z = drift.drift_z(r, wf.get("mean"), wf.get("std"))

    rc = st.get("last_recheck") if isinstance(st.get("last_recheck"), Mapping) else None
    rc_utc = rc.get("utc") if rc is not None and isinstance(rc.get("utc"), str) else None
    rc_passed = rc.get("passed") if rc is not None and isinstance(rc.get("passed"), bool) else None
    active = stage in paper.ACTIVE_STAGES
    rc_dt = _parse_utc(rc_utc)
    due = active and (rc_dt is None or (now - rc_dt).total_seconds() > int(cfg.promo.recheck_days) * 86400)

    stop_reason = None
    ps = st.get("paper_stopped")
    if isinstance(ps, Mapping):
        stop_reason = _ascii(ps.get("reason") or "ohne Grund")
    elif led is not None and led.get("status") == paper.STATUS_STOPPED:
        stop = led.get("stop") if isinstance(led.get("stop"), Mapping) else {}
        stop_reason = _ascii(stop.get("reason") or "ohne Grund")
    if stage == "retired":
        status = "retired"
    elif stage == "lab":
        status = "lab"
    elif not active:
        status = "unbekannte Stufe"
    elif stop_reason is not None:
        status = "gestoppt"
    else:
        status = "aktiv" if led is not None else "aktiv (noch kein Ledger)"
    return StatusRow(sid=sid, stage=stage, days_in_stage=days, has_ledger=led is not None, paper_pf=pf,
                     paper_return_pct=ret, drift_z=z, n_returns=n, recheck_utc=rc_utc,
                     recheck_passed=rc_passed, recheck_due=due, status=status, stop_reason=stop_reason)


def collect_status(cfg: Any, now: Optional[datetime] = None) -> StatusResult:
    """Stand aller Strategien einsammeln (siehe Modul-Docstring).

    Ruft zuerst paper.load_state(cfg) auf (wendet ein offenes Journal an - einzige
    Schreibwirkung). Kaputte desk.json/Ledger/portfolio.json -> DataError (nichts geraten).
    """
    t = _now(now)
    state = paper.load_state(cfg)
    desk, ledgers, pf = state["desk"], state["ledgers"], state["portfolio"]
    capital = float(pf["capital"]) if pf else float(cfg.paper.capital)
    pc = cfg.paper
    notes: List[str] = []
    if state["journal_applied"]:
        notes.append("Offenes paper-tick-Journal (Tick %s) wurde zuerst angewendet."
                     % state["journal_tick_utc"])
    notes.extend(_ascii(x) for x in state["journal_notes"])
    if pf and capital != float(pc.capital):
        notes.append("Kapital aus portfolio.json (%.2f) weicht von der Config (%.2f) ab - es gilt portfolio.json."
                     % (capital, float(pc.capital)))

    day_lock, day_info = False, ""
    day = risk.DayState.from_dict(pf["day"]) if pf and pf.get("day") is not None else None
    if day is not None and day.locked:
        if day.utc_date == risk.utc_date(t):
            day_lock = True
            day_info = "UTC-Tag %s%s" % (day.utc_date, (": " + _ascii(day.lock_reason)) if day.lock_reason else "")
        else:
            day_info = "Sperre vom %s ist abgelaufen (wird beim naechsten paper-tick aufgehoben)" % day.utc_date

    kill = risk.kill_active(cfg)
    rows = []
    strategies: Mapping[str, Any] = desk.get("strategies") or {}
    for sid in sorted(strategies, key=lambda s: _sort_key(s, str(strategies[s].get("stage")))):
        rows.append(_row(cfg, sid, strategies[sid], ledgers.get(sid), capital, t))
    orphans = sorted(set(ledgers) - set(strategies))
    if orphans:
        notes.append("Ledger ohne desk.json-Eintrag (zaehlen zur Equity): %s" % ", ".join(_ascii(o) for o in orphans))

    return StatusResult(
        now_utc=t.strftime(_ISO_FMT), capital=capital, equity=paper.portfolio_equity(ledgers, None, capital, state.get("archived")),
        n_ledgers=len(ledgers), kill=kill, kill_info=_kill_info(cfg) if kill else "", day_lock=day_lock,
        day_lock_info=day_info, open_positions=sum(1 for led in ledgers.values() if led.get("position")),
        max_open=int(pc.max_open_positions), last_tick_utc=(pf or {}).get("last_tick_utc"),
        drift_min_bars=int(pc.drift_min_bars), recheck_days=int(cfg.promo.recheck_days), rows=rows, notes=notes)


# ---------------------------------------------------------------------------
# Ausgabe
# ---------------------------------------------------------------------------
def _short_id(sid: str) -> str:
    sid = _ascii(sid)
    return sid if len(sid) <= ID_WIDTH else sid[:ID_WIDTH - 1] + "~"


def _cells(i: int, row: StatusRow, min_bars: int) -> List[str]:
    days = NA if row.days_in_stage is None else str(row.days_in_stage)
    pf = NA if row.paper_pf is None else "%.2f" % row.paper_pf
    ret = NA if row.paper_return_pct is None else "%+.2f%%" % row.paper_return_pct
    if row.drift_z is None:
        z = NA
    else:
        z = "%+.2f" % row.drift_z
        if row.n_returns < min_bars:
            z += "(n<%d)" % min_bars
    if row.recheck_utc is None:
        rc = "nie"
    else:
        word = {True: "bestanden", False: "durchgefallen"}.get(row.recheck_passed, "Fehler")  # type: ignore[arg-type]
        rc = "%s %s" % (row.recheck_utc[:10], word)
    if row.recheck_due:
        rc += " *"
    status = row.status
    if row.status == "gestoppt":
        reason = row.stop_reason or ""
        status = "gestoppt (Drift-Kill: %s)" % (reason if len(reason) <= 40 else reason[:37] + "...")
    return [str(i), _short_id(row.sid), _ascii(row.stage), days, pf, ret, z, rc, status]


def _line(cells: List[str]) -> str:
    out = []
    for (_, width, right), c in zip(_COLS, cells):
        out.append(c if width == 0 else (c.rjust(width) if right else c.ljust(width)))
    return "  ".join(out).rstrip()  # IDs enthalten '|', daher Leerzeichen als Spaltentrenner


def format_status(res: StatusResult) -> str:
    """ASCII-Text: Kopf (Equity, KILL, Tagesverlust-Sperre, offene Positionen), Tabelle, volle IDs."""
    lines = ["status %s (nur Paper - Echtgeld-Handel ist nicht Teil dieses Projekts)" % res.now_utc]
    if res.n_ledgers:
        lines.append("Portfolio-Equity: %.2f (Kapital %.2f, %+.2f%%)"
                     % (res.equity, res.capital, (res.equity / res.capital - 1.0) * 100.0))
    else:
        lines.append("Portfolio-Equity: %.2f (Kapital %.2f, noch keine Paper-Ledger)" % (res.equity, res.capital))
    lines.append("KILL: " + ("ja" + (" (%s)" % res.kill_info if res.kill_info else "") if res.kill else "nein"))
    lines.append("Tagesverlust-Sperre: " + ("ja" if res.day_lock else "nein")
                 + (" (%s)" % res.day_lock_info if res.day_lock_info else ""))
    lines.append("Offene Positionen: %d/%d" % (res.open_positions, res.max_open))
    lines.append("Letzter paper-tick: %s" % (res.last_tick_utc or "nie"))
    for n in res.notes:
        lines.append("Hinweis: " + n)
    lines.append("")
    if not res.rows:
        lines.append("keine Strategien")
        return "\n".join(_ascii(x) for x in lines)
    header = _line([c[0] for c in _COLS])
    lines += [header, "-" * len(header)]
    for i, row in enumerate(res.rows, 1):
        lines.append(_line(_cells(i, row, res.drift_min_bars)))
    lines += ["",
              "* = Recheck faellig (aktive Stufe, letzter Recheck aelter als %d Tage oder nie)" % res.recheck_days,
              "Drift-z mit (n<%d): weniger Paper-Bars als drift_min_bars - nur Information" % res.drift_min_bars,
              "",
              "Volle IDs (fuer promote --strategy \"ID\"):"]
    for i, row in enumerate(res.rows, 1):
        lines.append("%3d  %s" % (i, _ascii(row.sid)))
        if row.stop_reason is not None and row.status == "gestoppt":
            lines.append("     gestoppt: %s" % row.stop_reason)
    return "\n".join(_ascii(x) for x in lines)
