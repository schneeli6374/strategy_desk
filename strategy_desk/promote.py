"""Promotion-Pfad und Kill-Switch (SPEC §9, Phase 7b).

Stufen: lab -> paper -> match -> live_small -> full, dazu "retired" (endgueltig).
``promote`` befoerdert genau EINE Stufe und nur auf ausdruecklichen Aufruf; nie wird
eine Stufe uebersprungen. live_small und full sind reine Buchhaltung: Echtgeld-Handel
ist nicht Teil dieses Projekts, gebucht wird weiterhin nur Paper.

Regeln (Vertrag Phase 7b):

* lab -> paper: nur wenn last_confirmed_utc (nightly: alle 4 Gates erneut bestanden)
  NEUER ist als die letzte Herabstufung nach lab (history). Reaktivierung ohne
  Rueckwaertshandel: der alte Ledger wird nach state/paper/archive/ verschoben und
  paper_stopped entfernt (Historie behaelt den Grund) - der naechste paper-tick legt
  einen frischen Ledger an der letzten geschlossenen Bar an.
* paper -> match: Ledger aktiv, kein Drift-Stop, Paper-Dauer >= paper_min_days,
  Trades (+ offene Position) >= paper_min_trades, n(unit_returns) >= drift_min_bars,
  Drift-z >= match_min_drift_z, Paper-Drawdown <= drift_dd_factor * wf.max_drawdown.
* match -> live_small und live_small -> full: NUR mit --approve, zusaetzlich dieselben
  Konsistenz-Bedingungen (live_small -> full ausserdem >= live_small_min_days in live_small).
* full: hoechste Stufe; retired: endgueltig; unbekannte Stufe in desk.json: Fehler.
* KILL aktiv (state/KILL): jede Befoerderung wird abgelehnt (--retire bleibt erlaubt,
  es ist eine Herabstufung).
* Alle nicht erfuellten Bedingungen werden auf einmal gemeldet (ASCII, mit Zahlen).

Vor jedem Lesen/Schreiben wird paper.load_state(cfg) aufgerufen (wendet ein offenes
Journal eines abgebrochenen paper-ticks an); desk.json wird nur ueber nightly.save_desk
(atomar) geschrieben.

kill/unkill: state/KILL atomar anlegen bzw. entfernen, idempotent, jede Aenderung als
Zeile in state/kill_history.jsonl.
"""
from __future__ import annotations

import json
import math
import os
import tempfile
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional

from . import drift, nightly, paper, risk
from .net import DataError

STAGES = ("lab", "paper", "match", "live_small", "full")
STAGE_LAB = "lab"
STAGE_RETIRED = "retired"
KNOWN_STAGES = STAGES + (STAGE_RETIRED,)
APPROVE_STAGES = ("live_small", "full")
ARCHIVE_DIRNAME = "archive"
KILL_HISTORY_FILENAME = "kill_history.jsonl"
DAY_S = 86400.0

APPROVE_TEXT = ("Echtgeld-Stufe %s nur mit --approve (ausdrueckliche Freigabe). Echtgeld-Handel ist nicht "
                "Teil dieses Projekts - die Stufe ist reine Buchhaltung.")
KILL_REJECT = "KILL aktiv - erst unkill"
_ISO_FMT = "%Y-%m-%dT%H:%M:%SZ"


# ---------------------------------------------------------------------------
# Hilfen
# ---------------------------------------------------------------------------
def _ascii(text: Any) -> str:
    s = str(text)
    if s.isascii():
        return s
    from .cli import to_ascii

    return to_ascii(s)


def _now(now: Optional[datetime]) -> datetime:
    now = now or datetime.now(timezone.utc)
    if now.tzinfo is None:
        now = now.replace(tzinfo=timezone.utc)
    return now.astimezone(timezone.utc)


def _iso(dt: datetime) -> str:
    return dt.strftime(_ISO_FMT)


def _parse_utc(value: Any) -> Optional[datetime]:
    """ISO-Zeit ('2026-01-01T00:00:00Z' o. ae.) -> aware datetime (UTC); ungueltig -> None."""
    if not isinstance(value, str) or not value:
        return None
    try:
        dt = datetime.fromisoformat(value[:-1] + "+00:00" if value.endswith("Z") else value)
    except ValueError:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def _num(v: Any) -> Optional[float]:
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        return None
    f = float(v)
    return f if math.isfinite(f) else None


def _pct(x: float) -> str:
    return "%.2f%%" % (100.0 * x)


def _atomic_write(path: Path, text: str) -> None:
    """temp-Datei im selben Ordner + flush + fsync + os.replace (UTF-8)."""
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


# ---------------------------------------------------------------------------
# Ergebnis
# ---------------------------------------------------------------------------
@dataclass
class PromoteResult:
    """Ergebnis eines promote-Aufrufs. exit_code 0 = Stufe geaendert, 1 = abgelehnt."""

    ok: bool
    sid: str
    from_stage: Optional[str]
    to_stage: Optional[str]
    reasons: List[str] = field(default_factory=list)   # Ablehnungsgruende (alle auf einmal)
    notes: List[str] = field(default_factory=list)     # Hinweise
    exit_code: int = 1
    by: Optional[str] = None
    history_reason: Optional[str] = None
    archived: Optional[str] = None                     # Archivpfad des alten Ledgers (lab -> paper)
    desk_path: Optional[str] = None


def format_promote(res: PromoteResult) -> str:
    """ASCII-Text zum Ergebnis."""
    step = "%s -> %s" % (res.from_stage or "?", res.to_stage or "?")
    lines: List[str] = []
    if res.ok:
        lines.append("promote %s: %s (by %s)" % (res.sid, step, res.by))
        if res.history_reason:
            lines.append("  Grund: %s" % res.history_reason)
        if res.archived:
            lines.append("  Alter Ledger archiviert: %s" % res.archived)
    else:
        lines.append("promote %s: ABGELEHNT (%s)" % (res.sid, step))
        for r in res.reasons:
            lines.append("  - %s" % r)
    for n in res.notes:
        lines.append("  Hinweis: %s" % n)
    if res.ok:
        lines.append("desk.json gespeichert: %s" % res.desk_path)
    else:
        lines.append("Nichts geaendert.")
    return _ascii("\n".join(lines))


# ---------------------------------------------------------------------------
# Bedingungen
# ---------------------------------------------------------------------------
def _last_demotion_to_lab(st: Mapping[str, Any]) -> Any:
    """Zeit der letzten Herabstufung nach lab: (datetime|None, Fehlertext|None).

    Gezaehlt werden history-Eintraege mit to == "lab" und from != "lab" (nightly-
    Bestaetigungen 'lab -> lab' sind keine Herabstufung). Keiner vorhanden ->
    stage_since_utc. Ungueltige Zeit -> Fehler (nie raten).
    """
    for h in reversed(st.get("history") or []):
        if isinstance(h, Mapping) and h.get("to") == STAGE_LAB and h.get("from") != STAGE_LAB:
            t = _parse_utc(h.get("utc"))
            if t is None:
                return None, "history: Herabstufung nach lab ohne gueltige Zeit (%r)" % (h.get("utc"),)
            return t, None
    t = _parse_utc(st.get("stage_since_utc"))
    if t is None:
        return None, "keine Herabstufung nach lab in history und stage_since_utc ungueltig (%r)" % (
            st.get("stage_since_utc"),)
    return t, None


def _check_lab_to_paper(st: Mapping[str, Any], led: Optional[Mapping[str, Any]]) -> List[str]:
    reasons: List[str] = []
    demoted, err = _last_demotion_to_lab(st)
    if err:
        reasons.append(err)
    confirmed = _parse_utc(st.get("last_confirmed_utc"))
    if confirmed is None:
        reasons.append("erst neue Bestaetigung durch nightly noetig (last_confirmed_utc fehlt/ungueltig: %r)"
                       % (st.get("last_confirmed_utc"),))
    elif demoted is not None and not confirmed > demoted:
        reasons.append("erst neue Bestaetigung durch nightly noetig (letzte Bestaetigung %s ist nicht neuer "
                       "als die Herabstufung nach lab %s)" % (_iso(confirmed), _iso(demoted)))
    if led is not None and led.get("position"):
        pos = led["position"]
        reasons.append("alter Ledger hat noch eine offene Position (side %s, qty %.6g) - erst paper-tick "
                       "glattstellen lassen, sonst ginge die offene PnL verloren"
                       % (pos.get("side"), float(pos.get("qty") or 0.0)))
    return reasons


def _check_consistency(cfg: Any, st: Mapping[str, Any], led: Optional[Mapping[str, Any]], now: datetime,
                       *, paper_entry: bool) -> List[str]:
    """Konsistenz Paper vs. Walk-forward. paper_entry=True (paper -> match): zusaetzlich
    Paper-Dauer und Trade-Anzahl."""
    pc, promo = cfg.paper, cfg.promo
    reasons: List[str] = []
    stop = st.get("paper_stopped")
    if stop is not None:
        s = stop if isinstance(stop, Mapping) else {}
        reasons.append("Strategie gestoppt (paper_stopped %s: %s)" % (s.get("utc", "?"), s.get("reason", stop)))
    if led is None:
        reasons.append("kein Paper-Ledger vorhanden (state/paper/) - erst paper-tick laufen lassen")
    else:
        if led.get("status") != paper.STATUS_ACTIVE:
            stp = led.get("stop") or {}
            reasons.append("Ledger-Status %s statt active (%s)" % (led.get("status"), stp.get("reason", "-")))
        if paper_entry:
            started = _parse_utc(led.get("started_close_utc"))
            if started is None:
                reasons.append("Paper hat noch nicht begonnen (keine Paper-Bar gebucht, started_close_utc leer)")
            else:
                days = (now - started).total_seconds() / DAY_S
                if days < promo.paper_min_days:
                    reasons.append("Paper-Dauer %.2f Tage < %d Tage (seit %s)"
                                   % (days, promo.paper_min_days, _iso(started)))
            n_tr = len(led.get("trades") or []) + (1 if led.get("position") else 0)
            if n_tr < promo.paper_min_trades:
                reasons.append("nur %d Trade(s) (geschlossen + offene Position) < %d"
                               % (n_tr, promo.paper_min_trades))
        rets = led.get("unit_returns") or []
        n = len(rets)
        if n < pc.drift_min_bars:
            reasons.append("nur n=%d Paper-Returns < %d (drift_min_bars) - Drift-z noch nicht aussagekraeftig"
                           % (n, pc.drift_min_bars))
        wf = st.get("wf") if isinstance(st.get("wf"), Mapping) else {}
        z = drift.drift_z(rets, wf.get("mean"), wf.get("std"))
        if z is None:
            reasons.append("Drift-z nicht berechenbar (n=%d, wf.mean=%r, wf.std=%r)"
                           % (n, wf.get("mean"), wf.get("std")))
        elif z < promo.match_min_drift_z:
            reasons.append("Drift-z %.2f < %.2f (Paper nicht konsistent mit Walk-forward, n=%d)"
                           % (z, promo.match_min_drift_z, n))
        wf_dd = _num(wf.get("max_drawdown"))
        if wf_dd is None:
            reasons.append("wf.max_drawdown fehlt (%r) - Drawdown-Vergleich nicht moeglich"
                           % (wf.get("max_drawdown"),))
        else:
            dd = drift.paper_drawdown(rets)
            limit = float(pc.drift_dd_factor) * wf_dd
            if dd > limit:
                reasons.append("Paper-Drawdown %s > %g x WF-Drawdown %s = %s"
                               % (_pct(dd), pc.drift_dd_factor, _pct(wf_dd), _pct(limit)))
    return reasons


def _summary(cfg: Any, st: Mapping[str, Any], led: Mapping[str, Any], now: datetime) -> str:
    rets = led.get("unit_returns") or []
    wf = st.get("wf") if isinstance(st.get("wf"), Mapping) else {}
    z = drift.drift_z(rets, wf.get("mean"), wf.get("std"))
    parts = []
    started = _parse_utc(led.get("started_close_utc"))
    if started is not None:
        parts.append("Paper %.2f Tage" % ((now - started).total_seconds() / DAY_S))
    parts.append("%d Trade(s)" % (len(led.get("trades") or []) + (1 if led.get("position") else 0)))
    parts.append("n=%d" % len(rets))
    parts.append("Drift-z %.2f" % z if z is not None else "Drift-z n/a")
    parts.append("DD %s <= %s" % (_pct(drift.paper_drawdown(rets)),
                                  _pct(float(cfg.paper.drift_dd_factor) * float(wf["max_drawdown"]))))
    return ", ".join(parts)


# ---------------------------------------------------------------------------
# promote
# ---------------------------------------------------------------------------
def _archive_ledger(cfg: Any, sid: str, now: datetime) -> Optional[Path]:
    """Vorhandenen Ledger nach state/paper/archive/<Name>.<utc-kompakt>.json verschieben (os.replace)."""
    src = paper.ledger_path(cfg, sid)
    if not src.exists():
        return None
    adir = paper.paper_dir(cfg) / ARCHIVE_DIRNAME
    adir.mkdir(parents=True, exist_ok=True)
    stamp = now.strftime("%Y%m%dT%H%M%SZ")
    dst = adir / ("%s.%s.json" % (src.stem, stamp))
    k = 1
    while dst.exists():
        dst = adir / ("%s.%s-%d.json" % (src.stem, stamp, k))
        k += 1
    os.replace(str(src), str(dst))
    return dst


def promote(cfg: Any, sid: str, approve: bool = False, retire: bool = False, reason: Optional[str] = None,
            now: Optional[datetime] = None) -> PromoteResult:
    """Strategie ``sid`` (exakte ID) genau eine Stufe befoerdern bzw. mit retire=True auf retired setzen.

    Ruft zuerst paper.load_state(cfg) auf (offenes Journal anwenden). Abgelehnt ->
    PromoteResult(ok=False, exit_code=1, reasons=[alle Gruende]), nichts geschrieben.
    Erfolg -> history-Eintrag {"utc","from","to","reason","by"}, stage_since_utc, desk.json
    atomar ueber nightly.save_desk; exit_code 0. Kaputte Dateien -> DataError.
    """
    # Freigabe nur ausdruecklich: approve/retire muessen echte bool sein ("false", 1 usw. -> Fehler)
    if approve is not True and approve is not False:
        raise TypeError("approve muss True oder False sein, nicht %r" % (approve,))
    if retire is not True and retire is not False:
        raise TypeError("retire muss True oder False sein, nicht %r" % (retire,))
    t = _now(now)
    now_iso = _iso(t)
    sid = str(sid)
    state = paper.load_state(cfg)
    desk = state["desk"]
    strategies = desk["strategies"]
    res = PromoteResult(ok=False, sid=sid, from_stage=None, to_stage=None)
    if state.get("journal_tick_utc"):
        res.notes.append("offenes Journal des paper-ticks %s angewendet" % state["journal_tick_utc"])
    if sid not in strategies:
        ids = sorted(strategies)
        res.reasons.append("unbekannte Strategie-ID %r (exakte ID noetig, kein Praefix) - bekannte IDs: %s. "
                           "Tipp: IDs per 'status' anzeigen" % (sid, ", ".join(ids) if ids else "(keine)"))
        return res
    st = strategies[sid]
    stage = st.get("stage")
    res.from_stage = stage if isinstance(stage, str) else None
    if stage not in KNOWN_STAGES:
        res.reasons.append("unbekannte Stufe %r in desk.json (erlaubt: %s) - Datei pruefen, nichts geraten"
                           % (stage, ", ".join(KNOWN_STAGES)))
        return res
    if not isinstance(st.get("history", []), list):
        res.reasons.append("history in desk.json ist keine Liste - Datei pruefen")
        return res
    led = state["ledgers"].get(sid)
    kill = risk.kill_active(cfg)

    if retire:
        res.to_stage = STAGE_RETIRED
        if stage == STAGE_RETIRED:
            res.reasons.append("retired ist endgueltig - schon retired")
            return res
        if approve:
            res.notes.append("--approve bei --retire ohne Wirkung")
        if kill:
            res.notes.append("KILL aktiv - Herabstufung (retire) trotzdem erlaubt")
        by = "retire"
        text = "manuell (promote --retire)" + (": %s" % reason if reason else "")
        if led is not None and led.get("position"):
            res.notes.append("offene Paper-Position wird vom naechsten paper-tick glattgestellt")
    else:
        if reason:
            res.notes.append("--reason wirkt nur zusammen mit --retire (ignoriert)")
        if kill:
            res.reasons.append(KILL_REJECT)
        if stage == STAGE_RETIRED:
            res.reasons.append("retired ist endgueltig - keine Befoerderung moeglich")
            return res
        if stage == STAGES[-1]:
            res.reasons.append("hoechste Stufe (full) - keine weitere Befoerderung")
            return res
        target = STAGES[STAGES.index(stage) + 1]
        res.to_stage = target
        if target in APPROVE_STAGES:
            if not approve:
                res.reasons.append(APPROVE_TEXT % target)
        elif approve:
            res.notes.append("--approve nicht noetig fuer %s -> %s (Pruefungen unveraendert)" % (stage, target))
        if stage == STAGE_LAB:
            res.reasons.extend(_check_lab_to_paper(st, led))
        else:
            res.reasons.extend(_check_consistency(cfg, st, led, t, paper_entry=(stage == "paper")))
            if stage == "live_small":
                since = _parse_utc(st.get("stage_since_utc"))
                if since is None:
                    res.reasons.append("stage_since_utc ungueltig (%r) - Dauer in live_small unbekannt"
                                       % (st.get("stage_since_utc"),))
                else:
                    days = (t - since).total_seconds() / DAY_S
                    if days < cfg.promo.live_small_min_days:
                        res.reasons.append("Dauer in live_small %.2f Tage < %d Tage (seit %s)"
                                           % (days, cfg.promo.live_small_min_days, _iso(since)))
        if res.reasons:
            return res
        by = "promote --approve" if approve else "promote"
        if stage == STAGE_LAB:
            text = ("Reaktivierung: nightly-Bestaetigung %s neuer als Herabstufung nach lab %s"
                    % (_iso(_parse_utc(st["last_confirmed_utc"])), _iso(_last_demotion_to_lab(st)[0])))
        else:
            text = ("ausdrueckliche Freigabe (--approve), Buchhaltung only; " if target in APPROVE_STAGES
                    else "") + "Paper konsistent mit Walk-forward: " + _summary(cfg, st, led, t)

    archived: Optional[Path] = None
    if res.to_stage == "paper" and stage == STAGE_LAB:
        archived = _archive_ledger(cfg, sid, t)
        if archived is not None:
            text += "; alter Ledger archiviert (%s)" % archived.name
        if "paper_stopped" in st:
            st.pop("paper_stopped")
            res.notes.append("paper_stopped entfernt (Grund bleibt in history)")
        res.notes.append("naechster paper-tick legt einen frischen Ledger an der letzten geschlossenen Bar an "
                         "(kein Nachholen alter Bars)")
    st["stage"] = res.to_stage
    st["stage_since_utc"] = now_iso
    st.setdefault("history", []).append({"utc": now_iso, "from": stage, "to": res.to_stage,
                                         "reason": _ascii(text), "by": by})
    try:
        path = nightly.save_desk(cfg, desk)
    except BaseException:
        if archived is not None:  # Ledger zurueckverschieben, damit nichts halb geaendert bleibt
            try:
                os.replace(str(archived), str(paper.ledger_path(cfg, sid)))
            except OSError:
                pass
        raise
    if res.to_stage in APPROVE_STAGES:
        res.notes.append("Stufe %s ist reine Buchhaltung - gebucht wird weiterhin nur Paper" % res.to_stage)
    res.ok, res.exit_code, res.by, res.history_reason = True, 0, by, _ascii(text)
    res.archived = str(archived) if archived is not None else None
    res.desk_path = str(path)
    return res


# ---------------------------------------------------------------------------
# kill / unkill
# ---------------------------------------------------------------------------
@dataclass
class KillResult:
    """Ergebnis von kill/unkill: changed = Datei angelegt/entfernt; exit_code 0/1."""

    ok: bool
    changed: bool
    text: str
    exit_code: int = 0


def kill_history_path(cfg: Any) -> Path:
    return Path(cfg.paths.state) / KILL_HISTORY_FILENAME


def _append_history(cfg: Any, rec: Mapping[str, Any]) -> None:
    path = kill_history_path(cfg)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8", newline="\n") as fh:
        fh.write(json.dumps(dict(rec), ensure_ascii=False, sort_keys=True) + "\n")
        fh.flush()
        os.fsync(fh.fileno())


def kill(cfg: Any, reason: Optional[str] = None, now: Optional[datetime] = None) -> KillResult:
    """state/KILL atomar mit {"utc","reason"} anlegen; existiert schon -> Hinweis, unveraendert.

    Danach eine Zeile {"utc","action":"kill","reason"} in state/kill_history.jsonl
    (zuerst KILL, dann Historie - die Sperre hat Vorrang).
    """
    path = risk.kill_path(cfg)
    if risk.kill_active(cfg):
        return KillResult(True, False, "KILL ist schon gesetzt (%s) - Datei unveraendert" % path, 0)
    utc = _iso(_now(now))
    _atomic_write(path, json.dumps({"utc": utc, "reason": reason}, ensure_ascii=False) + "\n")
    text = "KILL gesetzt - paper-tick bucht nichts mehr, promote gesperrt (%s)" % path
    try:
        _append_history(cfg, {"utc": utc, "action": "kill", "reason": reason})
    except OSError as exc:
        return KillResult(False, True, _ascii(text + "\nFEHLER: kill_history.jsonl nicht geschrieben: %s" % exc), 1)
    return KillResult(True, True, _ascii(text), 0)


def unkill(cfg: Any, now: Optional[datetime] = None) -> KillResult:
    """state/KILL entfernen; fehlt -> Hinweis. Zeile {"utc","action":"unkill","since"} in
    state/kill_history.jsonl (since = utc aus der KILL-Datei, falls lesbar, sonst null).
    Ist state/KILL ein Ordner -> Fehler (manuell entfernen), nichts geaendert."""
    path = risk.kill_path(cfg)
    if not risk.kill_active(cfg):
        return KillResult(True, False, "KILL ist nicht gesetzt (%s) - nichts zu tun" % path, 0)
    if path.is_dir() and not path.is_symlink():
        return KillResult(False, False, "FEHLER: %s ist ein Ordner - bitte manuell entfernen" % path, 1)
    since = None
    try:
        d = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(d, dict) and isinstance(d.get("utc"), str):
            since = d["utc"]
    except (OSError, ValueError):
        pass
    os.unlink(str(path))
    utc = _iso(_now(now))
    text = ("KILL aufgehoben (gesetzt seit %s) - naechster paper-tick holt verpasste Bars nach"
            % (since or "unbekannt"))
    try:
        _append_history(cfg, {"utc": utc, "action": "unkill", "since": since})
    except OSError as exc:
        return KillResult(False, True, _ascii(text + "\nFEHLER: kill_history.jsonl nicht geschrieben: %s" % exc), 1)
    return KillResult(True, True, _ascii(text), 0)


__all__ = ["STAGES", "KNOWN_STAGES", "PromoteResult", "KillResult", "promote", "format_promote", "kill",
           "unkill", "kill_history_path", "DataError"]
