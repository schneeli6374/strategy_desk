"""Tests fuer research.py (Befehl research, Gate 1 -> 4 je Symbol x Template, SPEC §6, §13).

Teil 1 nutzt ein gefaktes gates-Modul (Spion fuer gates.run_gates): prueft Ablauf, Urteile,
Fehlerbehandlung, den OOS-Nutzungszaehler und die Ausgabe. Teil 2 nutzt die echten Module
gates + walkforward auf kleinen synthetischen Daten (End-to-End, Gate 1 bis 4).
Alle Tests schreiben den Zaehler in einen tmp-Ordner (nie in das Projekt-state/).
"""
from __future__ import annotations

import json
import re
import sys
import types
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
import pytest

import strategy_desk
from strategy_desk import oos_usage, research, strategies
from strategy_desk.config import Config
from strategy_desk.data import Bars, make_synthetic
from strategy_desk.net import DataError
from strategy_desk.oos_usage import OOSUsageError
from strategy_desk.research import ResearchResult, format_research, run_research
from strategy_desk.split import InsufficientData, split_dev_wf

BPD = 6  # Bars je Tag bei 4h
_ROOT: Dict[str, Any] = {}


@pytest.fixture(autouse=True)
def _tmp_root(tmp_path):
    """Jeder Test bekommt einen eigenen Projektordner (state/oos_usage.json landet dort)."""
    _ROOT["path"] = tmp_path
    yield
    _ROOT.clear()


# ---------------------------------------------------------------------------
# Hilfen
# ---------------------------------------------------------------------------
@dataclass
class FakeGate:
    """Gleiche Felder wie gates.GateResult (Vertrag)."""

    gate: int
    name: str
    passed: bool
    reason: str = ""
    metrics: Dict[str, Any] = field(default_factory=dict)
    p_value: Optional[float] = None
    perm_values: Optional[np.ndarray] = None
    n_perm: int = 0
    n_perm_done: int = 0
    early_stopped: bool = False
    chosen_params: Optional[Dict[str, Any]] = None
    sweep: Any = None
    seconds: float = 0.0
    wf: Any = None


def _g1(passed=True, reason=""):
    return FakeGate(
        gate=1, name="In-sample excellence", passed=passed, reason=reason,
        metrics={"pf": 1.3, "sharpe": 1.5, "n_trades": 120, "total_return": 0.456,
                 "max_drawdown": 0.123, "value_at": 1.3, "objective": "pf", "plateau_ratio": 0.85,
                 "frac_pf_gt_1": 0.9},
        chosen_params={"n": 40}, sweep=types.SimpleNamespace(plateau_ok=passed), seconds=1.25)


def _g2(passed=True, p=0.004, reason="", early=False, done=249, n=249, hits=0):
    return FakeGate(
        gate=2, name="Permutationstest", passed=passed, reason=reason,
        metrics={"real": 1.3, "p_value": p, "n_perm": n, "n_perm_done": done, "hits": hits,
                 "perm_mean": 1.01, "perm_std": 0.03, "perm_max": 1.1, "alpha": 0.01},
        p_value=p, perm_values=np.linspace(0.9, 1.1, done), n_perm=n, n_perm_done=done,
        early_stopped=early, chosen_params={"n": 40}, seconds=12.5)


def _fold(k, ret, n_oos=180, params=None):
    start = pd.Timestamp("2025-01-01", tz="UTC") + pd.Timedelta(days=30 * k)
    return types.SimpleNamespace(
        k=k, oos_start_time=start, oos_end_time=start + pd.Timedelta(days=30) - pd.Timedelta(hours=4),
        n_oos=n_oos, params=dict(params or {"n": 40 + k}), oos_return=ret, oos_pf=1.0 + ret,
        n_trades=3 + k, profitable=ret > 0, plateau_ok=True)


def _wf(n_folds=4, dropped=True):
    folds = [_fold(k, 0.02 if k % 3 else -0.01) for k in range(n_folds)]
    times = pd.date_range(folds[0].oos_start_time, folds[-1].oos_end_time, freq="4h", tz="UTC")
    return types.SimpleNamespace(
        template="x", objective="pf", D=600, folds=folds, dropped_last=dropped,
        oos_returns=np.zeros(len(times)), oos_positions=np.zeros(len(times)), oos_times=times,
        stats={}, value=1.234, oos_days=float(30 * n_folds), seconds=0.5)


def _g3(passed=True, reason="", n_folds=4, dropped=True):
    wf = _wf(n_folds, dropped)
    n_prof = sum(1 for f in wf.folds if f.profitable)
    return FakeGate(
        gate=3, name="Walk-forward", passed=passed, reason=reason,
        metrics={"pf": 1.234, "sharpe": 0.91, "total_return": 0.123, "max_drawdown": 0.081, "n_trades": 45,
                 "profitable_folds_frac": n_prof / n_folds, "n_folds": n_folds, "value": 1.234, "objective": "pf",
                 "oos_days": wf.oos_days, "dropped_last": dropped, "n_profitable_folds": n_prof,
                 "n_folds_plateau_ok": n_folds - 1, "train_days": 100.0, "wf_step_days": 30.0,
                 "g3_min_pf": 1.1, "g3_min_sharpe": 0.5, "g3_min_profitable_folds": 0.5},
        chosen_params=dict(wf.folds[-1].params), seconds=2.5, wf=wf)


def _g4(passed=True, p=0.0099, reason="", early=False, done=200, n=200, hits=1, alpha=0.05, oos_days=120.0):
    return FakeGate(
        gate=4, name="WF-Permutation", passed=passed, reason=reason,
        metrics={"real": 1.234, "p_value": p, "alpha": alpha, "oos_days": oos_days, "n_perm": n,
                 "n_perm_done": done, "hits": hits, "perm_mean": 0.98, "perm_std": 0.12, "perm_max": 1.3,
                 "min_p": 1.0 / (1 + n), "objective": "pf", "long_oos_days": 730.0},
        p_value=p, perm_values=np.linspace(0.8, 1.3, done), n_perm=n, n_perm_done=done,
        early_stopped=early, chosen_params={"n": 43}, seconds=95.0)


def _all4(**kw4):
    return [_g1(), _g2(), _g3(), _g4(**kw4)]


def _install_fake_gates(monkeypatch, behaviour):
    """Ersetzt strategy_desk.gates durch einen Spion; behaviour: Template-Name -> Liste oder Exception."""
    mod = types.ModuleType("strategy_desk.gates")
    mod.calls = []

    def run_gates(full, split, template, cfg, progress=None):
        mod.calls.append({"full": full, "split": split, "template": template.name, "progress": progress,
                          "df": full.df.copy(), "cfg": cfg})
        out = behaviour.get(template.name, [_g1(False, "PF 1.08 < 1.15")])
        if isinstance(out, BaseException):
            raise out
        return list(out)

    mod.run_gates = run_gates
    monkeypatch.setitem(sys.modules, "strategy_desk.gates", mod)
    monkeypatch.setattr(strategy_desk, "gates", mod, raising=False)
    return mod


def _cfg(train_days=100, wf_min=20, templates=None, **kw):
    cfg = Config()
    cfg.paths.root = _ROOT["path"]
    cfg.train_days = train_days
    cfg.gates.wf_min_days = wf_min
    cfg.research.templates = list(templates or [])
    for k, v in kw.items():
        setattr(cfg, k, v)
    return cfg.validate()


def _usage_file(cfg):
    return cfg.paths.state / "oos_usage.json"


def _bars(n=(100 + 30) * BPD, seed=3, edge=None, symbol="BTC"):
    return Bars(make_synthetic("4h", n, seed, edge), symbol, "4h", "synthetic",
                {"notice": "Synthetische Testdaten", "cache": "generated"})


def _no_load(monkeypatch):
    from strategy_desk import data

    def boom(*a, **k):
        raise AssertionError("load_bars darf hier nicht aufgerufen werden")

    monkeypatch.setattr(data, "load_bars", boom)


FIVE = ["ema_cross", "donchian", "rsi_revert", "zscore_revert", "tsmom"]


def _five_behaviour():
    return {
        "ema_cross": [_g1(), _g2(False, p=0.2, reason="p = 0.2000 >= alpha 0.01")],
        "donchian": [_g1(False, "PF 1.08 < 1.15; nur 12 Trades < 30")],
        "rsi_revert": [_g1(), _g2(), _g3(False, "WF-PF 1.04 < 1.10; nur 25 % profitable Folds < 50 % (1 von 4)")],
        "zscore_revert": [_g1(), _g2(), _g3(), _g4(False, p=0.3, reason="p = 0.3000 >= alpha 0.05")],
        "tsmom": _all4(),
    }


# ---------------------------------------------------------------------------
# Ablauf und Urteile (gefaktes gates-Modul)
# ---------------------------------------------------------------------------
def test_verdicts_in_template_order(monkeypatch):
    fake = _install_fake_gates(monkeypatch, _five_behaviour())
    cfg = _cfg(templates=FIVE)
    res = run_research("BTC", cfg, bars=_bars(), progress=False)
    assert [r.template for r in res] == FIVE  # nie nach Ergebnis sortiert
    assert [c["template"] for c in fake.calls] == FIVE
    v = {r.template: r for r in res}
    assert v["ema_cross"].verdict == "abgelehnt in Gate 2" and v["ema_cross"].reason == "p = 0.2000 >= alpha 0.01"
    assert v["donchian"].verdict == "abgelehnt in Gate 1"
    assert v["donchian"].reason == "PF 1.08 < 1.15; nur 12 Trades < 30"
    assert v["rsi_revert"].verdict == "abgelehnt in Gate 3" and v["rsi_revert"].reason.startswith("WF-PF 1.04")
    assert v["zscore_revert"].verdict == "abgelehnt in Gate 4"
    assert v["zscore_revert"].reason == "p = 0.3000 >= alpha 0.05"
    assert v["tsmom"].verdict == "bestanden (alle 4 Gates)" and v["tsmom"].passed_all
    assert v["tsmom"].reason == ("alle 4 Gates bestanden (Gate 2: p = 0.0040; Gate 3: WF-PF 1.23, WF-Sharpe 0.91, "
                                 "Gesamtreturn 12.30 %; Gate 4: p = 0.0099)"
                                 " | ACHTUNG nicht SPEC-konform: train_days 100 statt 1460 (SPEC: 4 Jahre)")
    assert "Permutationen (SPEC" not in v["tsmom"].reason  # Permutationszahlen sind SPEC-konform
    assert [r.passed_all for r in res] == [False, False, False, False, True]
    assert [r.oos_used for r in res] == [False, False, True, True, True]
    for r in res:
        assert isinstance(r, ResearchResult)
        assert r.symbol == "BTC" and r.objective == "pf" and r.tf == "4h" and r.source == "synthetic"
        assert r.edge == strategies.get(r.template).edge and r.who_loses == strategies.get(r.template).who_loses
        assert r.split is not None and r.split.n_dev == 100 * BPD
        assert r.started_utc.endswith("Z") and r.seconds >= 0.0
        assert r.notes == ["Synthetische Testdaten"]
        assert r.settings["train_days"] == 100 and r.settings["perm2"] == 1000 and r.settings["perm4"] == 200
        assert r.settings["g4_alpha_short"] == 0.05 and r.settings["wf_step_days"] == 30
    assert all(c["progress"] is False for c in fake.calls)


def test_all_templates_by_default(monkeypatch):
    fake = _install_fake_gates(monkeypatch, {})
    res = run_research("BTC", _cfg(), bars=_bars(), progress=False)
    assert [r.template for r in res] == strategies.names()
    assert len(fake.calls) == len(strategies.names())
    assert all(r.verdict == "abgelehnt in Gate 1" for r in res)


def test_run_gates_gets_fresh_full_bars_and_split(monkeypatch):
    """Spion: run_gates bekommt je Template ein NEUES Bars-Objekt mit allen Bars + den Split."""
    fake = _install_fake_gates(monkeypatch, {})
    bars = _bars(edge=0.5)
    cfg = _cfg(templates=["tsmom", "donchian", "ema_cross"])
    res = run_research("BTC", cfg, bars=bars, progress=None)
    sp = split_dev_wf(bars, cfg.train_days, cfg.gates.wf_min_days)
    assert res[0].split == sp
    fulls = [c["full"] for c in fake.calls]
    assert len({id(f) for f in fulls}) == 3 and all(f is not bars for f in fulls)
    for c in fake.calls:
        f = c["full"]
        assert isinstance(f, Bars) and len(f) == len(bars) and f.meta["role"] == "full"
        assert (f.symbol, f.tf, f.source) == ("BTC", "4h", "synthetic")
        pd.testing.assert_frame_equal(c["df"], bars.df)
        assert not np.shares_memory(f.df["close"].to_numpy(), bars.df["close"].to_numpy())
        assert c["split"] == sp and c["cfg"] is cfg and c["progress"] is None


def test_template_error_continues(monkeypatch):
    fake = _install_fake_gates(monkeypatch, {
        "ema_cross": RuntimeError("kaputt ä"),
        "donchian": DataError("Sweep: zu wenige Bars"),
        "rsi_revert": InsufficientData("keine Walk-forward-Fold moeglich: zu kurz"),
        "tsmom": _all4(),
    })
    res = run_research("BTC", _cfg(templates=["ema_cross", "donchian", "rsi_revert", "tsmom"]), bars=_bars(),
                       progress=False)
    assert [c["template"] for c in fake.calls] == ["ema_cross", "donchian", "rsi_revert", "tsmom"]
    assert res[0].verdict == "fehler: RuntimeError: kaputt ä" and res[0].is_error
    assert res[0].gates == [] and not res[0].passed_all and res[0].split is not None and not res[0].oos_used
    assert res[1].verdict == "fehler: Sweep: zu wenige Bars"
    assert res[2].verdict == "insufficient_data" and not res[2].is_error
    assert res[2].reason == "insufficient_data: keine Walk-forward-Fold moeglich: zu kurz"
    assert res[3].verdict == "bestanden (alle 4 Gates)"
    assert [r.oos_used for r in res] == [False, False, False, True]
    text = format_research(res, show_times=False)
    text.encode("ascii")
    assert "kaputt ae" in text and "fehler: 2" in text and "insufficient_data: 1" in text


def test_incomplete_or_wrong_gate_lists_are_errors(monkeypatch):
    _install_fake_gates(monkeypatch, {"tsmom": [_g1(), _g2()], "donchian": [],
                                      "ema_cross": [_g1(), _g2(), _g4(), _g3()]})
    res = run_research("BTC", _cfg(templates=["tsmom", "donchian", "ema_cross"]), bars=_bars(), progress=False)
    assert res[0].verdict == "fehler: Gate-Kette unvollstaendig (ausgefuehrt: Gate 1, 2)"
    assert res[1].verdict == "fehler: keine Gate-Ergebnisse"
    assert res[2].verdict == "fehler: Gate-Kette unvollstaendig (ausgefuehrt: Gate 1, 2, 4, 3)"
    assert not any(r.passed_all for r in res)


def test_failed_gate_without_reason_gets_text(monkeypatch):
    _install_fake_gates(monkeypatch, {"tsmom": [_g1(), _g2(), _g3(), _g4(False, reason="")]})
    res = run_research("BTC", _cfg(templates=["tsmom"]), bars=_bars(), progress=False)
    assert res[0].verdict == "abgelehnt in Gate 4" and res[0].reason == "Gate 4 nicht bestanden"


def test_spec_warnings_in_passed_reason(monkeypatch):
    _install_fake_gates(monkeypatch, {"tsmom": _all4(), "donchian": [_g1(False, "PF 1.0 < 1.15")]})
    cfg = _cfg(templates=["tsmom", "donchian"], perm2=100, perm4=50)
    res = run_research("BTC", cfg, bars=_bars(), progress=False)
    assert res[0].reason.endswith(" | ACHTUNG nicht SPEC-konform: nur 100 Permutationen (SPEC: 1000); "
                                  "nur 50 Gate-4-Permutationen (SPEC: >= 200); train_days 100 statt 1460 (SPEC: 4 Jahre)")
    assert "ACHTUNG" not in res[1].reason  # nur im Urteil "bestanden"
    cfg.gates.g4_alpha_short = 0.1
    res = run_research("BTC", cfg, bars=_bars(), progress=False)
    assert "Gate-4-alpha 0.1 / 0.01 lockerer als SPEC (0.05 / 0.01)" in res[0].reason


def test_insufficient_data_too_short(monkeypatch):
    fake = _install_fake_gates(monkeypatch, {})
    logs: List[str] = []
    cfg = _cfg(templates=["tsmom", "donchian"])
    res = run_research("BTC", cfg, bars=_bars(n=80 * BPD), progress=False, log=logs.append)
    assert fake.calls == []
    assert [r.template for r in res] == ["tsmom", "donchian"]
    for r in res:
        assert r.verdict == "insufficient_data" and not r.passed_all and r.oos_usage is None
        assert r.split is None and r.gates == [] and r.reason.startswith("insufficient_data:")
        assert r.n_bars == 80 * BPD and r.data_start is not None
    assert logs and "insufficient_data" in logs[0]
    text = format_research(res, show_times=False)
    assert "Aufteilung     nicht moeglich" in text and "insufficient_data: 2" in text
    assert "OOS-Nutzung" not in text and "OOS benutzt" not in text
    assert not _usage_file(cfg).exists()


def test_insufficient_data_short_walk_forward(monkeypatch):
    fake = _install_fake_gates(monkeypatch, {})
    res = run_research("BTC", _cfg(templates=["tsmom"]), bars=_bars(n=(100 + 10) * BPD), progress=False)
    assert fake.calls == []
    assert res[0].verdict == "insufficient_data" and "Walk-forward" in res[0].reason


def test_templates_dedup_and_unknown(monkeypatch):
    _no_load(monkeypatch)
    cfg = _cfg(templates=["tsmom", "donchian", "tsmom"])
    assert research.resolve_templates(cfg) == ["tsmom", "donchian"]
    with pytest.raises(ValueError, match="Template 'nope' unbekannt"):
        run_research("BTC", _cfg(templates=["tsmom", "nope"]))  # vor dem Laden


def test_loads_bars_when_not_given(monkeypatch):
    from strategy_desk import data

    _install_fake_gates(monkeypatch, {})
    calls = []
    bars = _bars(symbol="ETH")

    def load_bars(sym, cfg):
        calls.append((sym, cfg))
        return bars

    monkeypatch.setattr(data, "load_bars", load_bars)
    cfg = _cfg(templates=["tsmom"])
    cfg.registry.check = False  # Registry-Pruefung hat eigene Tests
    res = run_research("eth", cfg, progress=False)
    assert calls == [("eth", cfg)] and res[0].symbol == "ETH"


def test_load_error_propagates(monkeypatch):
    from strategy_desk import data

    _install_fake_gates(monkeypatch, {})

    def load_bars(sym, cfg):
        raise DataError("keine Daten fuer XXX (URL https://x, HTTP-Status 404)")

    monkeypatch.setattr(data, "load_bars", load_bars)
    cfg = _cfg(templates=["tsmom"])
    cfg.registry.check = False
    with pytest.raises(DataError, match="HTTP-Status 404"):
        run_research("XXX", cfg, progress=False)


def test_log_callback(monkeypatch):
    _install_fake_gates(monkeypatch, {"donchian": _all4()})
    logs: List[str] = []
    run_research("BTC", _cfg(templates=["tsmom", "donchian"]), bars=_bars(), progress=False, log=logs.append)
    assert len(logs) == 4
    assert logs[0].startswith("[BTC 1/2] tsmom: Gate 1+2 auf dem Entwicklungsfenster (600 Bars), Gate 3+4 "
                              "auf dem Walk-forward-Bereich (180 Bars)")
    assert logs[1].startswith("[BTC 1/2] tsmom: abgelehnt in Gate 1 (") and logs[1].endswith(" s)")
    assert logs[3].startswith("[BTC 2/2] donchian: bestanden (alle 4 Gates) (")


# ---------------------------------------------------------------------------
# OOS-Nutzungszaehler (SPEC §13)
# ---------------------------------------------------------------------------
def test_oos_counter_counts_only_ideas_reaching_gate3(monkeypatch):
    _install_fake_gates(monkeypatch, _five_behaviour())
    cfg = _cfg(templates=FIVE)
    bars = _bars()
    res = run_research("BTC", cfg, bars=bars, progress=False)
    sp = split_dev_wf(bars, cfg.train_days, cfg.gates.wf_min_days)
    key = oos_usage.split_key(bars, sp)
    assert key == "synthetic|BTC|4h|%s|%s" % (sp.wf_start_time.strftime("%Y-%m-%dT%H:%M:%SZ"),
                                              sp.wf_end_time.strftime("%Y-%m-%dT%H:%M:%SZ"))
    data = json.loads(_usage_file(cfg).read_text(encoding="utf-8"))
    assert list(data) == [key]
    # Gate 3 erreicht: rsi_revert (abgelehnt in 3), zscore_revert (abgelehnt in 4), tsmom (bestanden)
    assert data[key]["count"] == 3 and data[key]["templates"] == ["rsi_revert", "zscore_revert", "tsmom"]
    st = res[0].oos_usage
    assert st is not None and st.count == 3 and st.key == key
    assert all(r.oos_usage is st for r in res)  # gleicher Stand fuer alle Templates des Symbols


def test_oos_counter_persists_and_warns_from_two(monkeypatch):
    _install_fake_gates(monkeypatch, {"tsmom": _all4(), "donchian": [_g1(False, "PF 1.0 < 1.15")]})
    cfg = _cfg(templates=["tsmom", "donchian"])
    first = run_research("BTC", cfg, bars=_bars(), progress=False)
    assert first[0].oos_usage.count == 1
    text1 = format_research(first, show_times=False)
    assert "ACHTUNG Multiple Testing" not in text1 and "Mehrfachtest   " not in text1
    assert "Bewertet       1 Idee(n) insgesamt auf diesem Fenster (tsmom)" in text1
    assert "Dieser Lauf    1 von 2 Idee(n) auf OOS bewertet (Gate 3 erreicht)" in text1
    assert "Ideen in diesem Lauf: 2 (alle Symbol x Template) | davon auf OOS bewertet (Gate 3 erreicht): 1" in text1
    # naechster Lauf (neue Config, gleicher Ordner) -> Zaehler aus der Datei
    second = run_research("BTC", _cfg(templates=["tsmom", "donchian"]), bars=_bars(), progress=False)
    assert second[0].oos_usage.count == 2
    text2 = format_research(second, show_times=False)
    text2.encode("ascii")
    warn = "ACHTUNG Multiple Testing: auf diesem OOS-Fenster wurden bereits 2 Ideen bewertet"
    assert warn in text2
    assert "Mehrfachtest   " + warn in text2  # im Block der bestandenen Idee
    assert "ACHTUNG Multiple Testing (BTC synthetic 4h): auf diesem OOS-Fenster wurden bereits 2 Ideen bewertet" \
        in text2  # in der Zusammenfassung
    assert text2.count("Mehrfachtest   ") == 1  # nur bei der bestandenen Idee
    # Urteile/Gruende haengen nicht vom Zaehlerstand ab
    assert [(r.verdict, r.reason) for r in first] == [(r.verdict, r.reason) for r in second]


def test_oos_counter_overlapping_window_after_data_update(monkeypatch):
    """Neue Bars (wf_end waechst) -> neuer Schluessel, aber die Warnung zaehlt ueberlappende Fenster mit."""
    _install_fake_gates(monkeypatch, {"tsmom": _all4()})
    cfg = _cfg(templates=["tsmom"])
    run_research("BTC", cfg, bars=_bars(n=130 * BPD), progress=False)
    res = run_research("BTC", cfg, bars=_bars(n=131 * BPD), progress=False)
    st = res[0].oos_usage
    assert st.count == 1 and st.overlap_count == 2 and st.overlap_windows == 2
    text = format_research(res, show_times=False)
    assert ("ACHTUNG Multiple Testing: auf ueberlappenden OOS-Fenstern (synthetic BTC, 2 Fenster) wurden "
            "insgesamt 2 Ideen bewertet") in text
    assert len(json.loads(_usage_file(cfg).read_text(encoding="utf-8"))) == 2


def test_oos_counter_recorded_immediately(monkeypatch):
    """Abbruch (Strg+C) im zweiten Template: die Bewertung des ersten ist schon gezaehlt."""
    _install_fake_gates(monkeypatch, {"tsmom": _all4(), "donchian": KeyboardInterrupt()})
    cfg = _cfg(templates=["tsmom", "donchian"])
    with pytest.raises(KeyboardInterrupt):
        run_research("BTC", cfg, bars=_bars(), progress=False)
    data = json.loads(_usage_file(cfg).read_text(encoding="utf-8"))
    assert [e["count"] for e in data.values()] == [1]


def test_record_usage_false_writes_nothing(monkeypatch):
    _install_fake_gates(monkeypatch, {"tsmom": _all4()})
    cfg = _cfg(templates=["tsmom"])
    res = run_research("BTC", cfg, bars=_bars(), progress=False, record_usage=False)
    assert res[0].oos_used and res[0].oos_usage is None
    assert not cfg.paths.state.exists()
    text = format_research(res, show_times=False)
    assert "--- OOS-Nutzung" not in text
    assert "davon auf OOS bewertet (Gate 3 erreicht): 1" in text


def test_broken_usage_file_aborts_before_gates(monkeypatch):
    fake = _install_fake_gates(monkeypatch, {"tsmom": _all4()})
    cfg = _cfg(templates=["tsmom"])
    f = _usage_file(cfg)
    f.parent.mkdir(parents=True)
    f.write_bytes(b'{"kaputt": ')
    with pytest.raises(OOSUsageError, match="beschaedigt"):
        run_research("BTC", cfg, bars=_bars(), progress=False)
    assert fake.calls == []  # nichts gerechnet
    assert f.read_bytes() == b'{"kaputt": '  # nicht ueberschrieben


def test_usage_write_error_is_data_error(monkeypatch):
    _install_fake_gates(monkeypatch, {"tsmom": _all4()})

    def broken(path, data):
        raise OSError("schreibgeschuetzt")

    monkeypatch.setattr(oos_usage, "save_usage", broken)
    with pytest.raises(DataError, match="konnte nicht gespeichert werden.*schreibgeschuetzt"):
        run_research("BTC", _cfg(templates=["tsmom"]), bars=_bars(), progress=False)


def test_verdict_independent_of_other_templates(monkeypatch):
    _install_fake_gates(monkeypatch, _five_behaviour())
    both = run_research("BTC", _cfg(templates=FIVE), bars=_bars(), progress=False)
    alone = run_research("BTC", _cfg(templates=["tsmom"]), bars=_bars(), progress=False)
    assert (both[-1].verdict, both[-1].reason) == (alone[0].verdict, alone[0].reason)
    assert (both[-1].oos_usage.count, alone[0].oos_usage.count) == (3, 4)  # Zaehler laeuft weiter ...
    for r in (both[-1], alone[0]):
        r.oos_usage = None  # ... der Block ohne Zaehler-Hinweis ist identisch
    assert research.format_block(both[-1], show_times=False) == research.format_block(alone[0], show_times=False)


# ---------------------------------------------------------------------------
# Ausgabe
# ---------------------------------------------------------------------------
def _results(monkeypatch):
    _install_fake_gates(monkeypatch, {
        "ema_cross": [_g1(), _g2(False, p=0.0123, done=150, n=1000, hits=1, early=True,
                                 reason="p >= 0.0123 nach 150 von 1000 Permutationen - nicht mehr bestehbar")],
        "donchian": [_g1(False, "Sharpe 0.52 < 0.80")],
        "rsi_revert": [_g1(), _g2(), _g3(False, "WF-Sharpe 0.31 < 0.50", n_folds=30, dropped=False)],
        "tsmom": [_g1(), _g2(), _g3(), _g4(p=0.04999)],
    })
    return run_research("BTC", _cfg(templates=["ema_cross", "donchian", "rsi_revert", "tsmom"]), bars=_bars(),
                        progress=False)


def test_format_research_content(monkeypatch):
    res = _results(monkeypatch)
    text = format_research(res)
    text.encode("ascii")
    assert text.count("=== Research BTC |") == 4
    assert "=== Research BTC | tsmom | Ziel pf ===" in text
    assert "Hinweis BTC: Synthetische Testdaten" in text and text.count("Synthetische Testdaten") == 1
    for label in ("Edge", "Wer verliert", "Daten", "Entwicklung", "Walk-forward", "Urteil", "Grund", "OOS benutzt"):
        assert "\n%s " % label in text, label
    assert strategies.get("tsmom").edge[:40] in text
    assert "600 Bars -> Gate 1+2" in text and "100.0 Tage" in text
    assert "180 Bars -> Gate 3+4 (OOS)" in text and "Phase 4b" not in text
    # Gate 1
    assert "n=40 (Plateau-Mitte, nicht die Spitze)" in text
    assert "PF 1.30 | Sharpe 1.50 | Trades 120 | Gesamtreturn 45.60 % | Max-DD 12.30 %" in text
    assert "ok | Quote 0.85 | PF > 1 in 90.0 % der Zellen" in text
    # Gate 2
    assert "0.0040 (bestanden bei p < 0.01)" in text
    assert "249 von 249 gerechnet | Treffer perm >= real: 0" in text
    assert "real 1.300 | perm Mittel 1.010, Std 0.030, Max 1.100" in text
    assert "frueh abgebrochen" in text and "150 von 1000 gerechnet" in text
    assert "p-Wert         >= 0.0123 (untere Schranke; bestanden bei p < 0.01)" in text
    # Gate 3
    assert ("--- Gate 3: Walk-forward (auf den letzten 100 Tagen optimieren, 30 Tage handeln, neu optimieren, "
            "weiterrollen) ---") in text
    assert ("Folds          4 | OOS 2025-01-01 00:00 .. 2025-04-30 20:00 UTC, 120.0 Tage | letzte Fold verworfen "
            "(< 1/3 der Schrittlaenge, zaehlt nicht als OOS)") in text
    assert "Kennzahlen     WF-PF 1.23 | WF-Sharpe 0.91 | Gesamtreturn 12.30 % | Max-DD 8.10 % | Trades 45" in text
    assert "Ziel           pf = 1.234 (OOS-Returns aneinandergehaengt; realer Wert fuer Gate 4)" in text
    assert "Profit. Folds  2 von 4 (50.0 %; Minimum 50 %)" in text
    assert "Letzte Wahl    n=43 (Plateau-Mitte der letzten Fold; Plateau ok in 3 von 4 Folds)" in text
    assert "Schwellen      WF-PF >= 1.10, WF-Sharpe >= 0.50, Gesamtreturn > 0, profitable Folds >= 50 %" in text
    assert "Folds (Parameter je Fold nur auf Daten vor ihrem OOS-Bereich gewaehlt):" in text
    assert "letzte Fold behalten" in text  # rsi_revert
    assert "ABGELEHNT - WF-Sharpe 0.31 < 0.50" in text
    # Gate 4: p nahe alpha mit genug Stellen (format_p), alpha-Begruendung
    assert ("--- Gate 4: Walk-forward-Permutation (nur Daten nach dem ersten Fenster permutiert, auf jeder "
            "Version kompletter Walk-forward) ---") in text
    assert "p-Wert         0.04999 (bestanden bei p < 0.05)" in text
    assert "alpha          0.05, weil OOS 120.0 Tage < 730 Tage (ab 730 Tagen: 0.01)" in text
    assert "Permutationen  200 von 200 gerechnet | Treffer perm >= real: 1" in text
    assert "Werte (pf)     real (WF) 1.234 | perm Mittel 0.980, Std 0.120, Max 1.300" in text
    # nicht ausgefuehrte Gates
    assert ("--- Gate 2-4: nicht ausgefuehrt (Gate 1 abgelehnt; Reihenfolge fest, Abbruch beim ersten Durchfall; "
            "Walk-forward-Bereich (OOS) nicht bewertet) ---") in text
    assert "--- Gate 3+4: nicht ausgefuehrt (Gate 2 abgelehnt;" in text
    assert "--- Gate 4: nicht ausgefuehrt (Gate 3 abgelehnt; Reihenfolge fest, Abbruch beim ersten Durchfall) ---" \
        in text
    assert "ABGELEHNT - Sharpe 0.52 < 0.80" in text
    assert text.count("OOS benutzt    ja (Gate 3 erreicht") == 2
    assert text.count("OOS benutzt    nein (Walk-forward-Bereich nicht bewertet)") == 2
    # OOS-Nutzung je Symbol
    assert "--- OOS-Nutzung BTC (Multiple Testing, SPEC 13) ---" in text
    assert "Bewertet       2 Idee(n) insgesamt auf diesem Fenster (rsi_revert, tsmom)" in text
    assert "ACHTUNG Multiple Testing: auf diesem OOS-Fenster wurden bereits 2 Ideen bewertet" in text
    assert "Zeitraum       erste Bewertung " in text
    # Zusammenfassung
    assert "=== Zusammenfassung: 4 Idee(n) (1 Symbol(e) x 4 Template(s)), Ziel pf ===" in text
    assert "Symbol | Template   | Urteil                   | Grund" in text
    assert "BTC    | ema_cross  | abgelehnt in Gate 2      | p >= 0.0123" in text
    assert "BTC    | donchian   | abgelehnt in Gate 1      | Sharpe 0.52 < 0.80" in text
    assert "BTC    | rsi_revert | abgelehnt in Gate 3      | WF-Sharpe 0.31 < 0.50" in text
    assert "BTC    | tsmom      | bestanden (alle 4 Gates) | alle 4 Gates bestanden (Gate 2: p = 0.0040;" in text
    assert "Gate 4: p = 0.04999)" in text
    assert ("Bestanden (alle 4 Gates): 1 von 4 | abgelehnt: 3 (Gate 1: 1, Gate 2: 1, Gate 3: 1, Gate 4: 0) | "
            "insufficient_data: 0 | fehler: 0") in text
    assert "Ideen in diesem Lauf: 4 (alle Symbol x Template) | davon auf OOS bewertet (Gate 3 erreicht): 2" in text
    assert "Laufzeit" in text and "Start (UTC)" in text


def test_fold_table_shortened_for_many_folds(monkeypatch):
    res = _results(monkeypatch)
    block = research.format_block(res[2], show_times=False)
    assert "Folds          30 |" in block
    assert "... (%d Folds ausgelassen) ..." % (30 - research.MAX_FOLD_ROWS) in block
    def fold_rows(text):
        return [ln for ln in text.splitlines() if re.match(r"^ +\d+ +20\d\d-\d\d-\d\d ", ln)]

    rows = fold_rows(block)
    assert len(rows) == research.MAX_FOLD_ROWS
    assert rows[0].split()[0] == "0" and rows[-1].split()[0] == "29"  # erste und letzte Folds
    full = research.format_block(res[3], show_times=False)
    assert "ausgelassen" not in full and len(fold_rows(full)) == 4


def test_format_deterministic_and_times_hideable(monkeypatch):
    res = _results(monkeypatch)
    a = format_research(res, show_times=False)
    assert a == format_research(res, show_times=False)
    assert "Laufzeit" not in a and "Start (UTC)" not in a and "erste Bewertung" not in a
    for r in res:
        r.seconds += 99.0
        r.started_utc = "1999-01-01T00:00:00Z"
        for g in r.gates:
            g.seconds += 5.0
    res[0].oos_usage.first_utc = "1999-01-01T00:00:00Z"
    assert format_research(res, show_times=False) == a
    assert format_research(res, show_times=True) != a


def test_format_robust_against_missing_values(monkeypatch):
    g1 = FakeGate(gate=1, name="x", passed=True, metrics={"pf": float("nan"), "sharpe": None})
    g2 = FakeGate(gate=2, name="y", passed=True)
    g3 = FakeGate(gate=3, name="z", passed=True)  # ohne metrics und ohne wf
    g4 = FakeGate(gate=4, name="w", passed=False, reason="", metrics={"alpha": 0.05})  # nicht gerechnet
    _install_fake_gates(monkeypatch, {"tsmom": [g1, g2, g3, g4]})
    res = run_research("BTC", _cfg(templates=["tsmom"]), bars=_bars(), progress=False)
    text = format_research(res)
    text.encode("ascii")
    assert "PF n/a | Sharpe n/a | Trades n/a" in text and "Plateau        n/a" in text
    assert "Folds          n/a | OOS n/a, n/a Tage | letzte Fold: n/a" in text
    assert "WF-PF n/a | WF-Sharpe n/a" in text
    assert "p-Wert         n/a (nicht gerechnet; bestanden bei p < 0.05)" in text
    assert "ABGELEHNT - ohne Grund" in text and "Gate 4 nicht bestanden" in text


def test_format_empty_and_multi_symbol(monkeypatch):
    assert "Keine Ergebnisse." in format_research([])
    _install_fake_gates(monkeypatch, {"tsmom": _all4()})
    cfg = _cfg(templates=["tsmom", "donchian"])
    res = run_research("BTC", cfg, bars=_bars(), progress=False) + \
        run_research("ETH", cfg, bars=_bars(symbol="ETH", seed=4), progress=False)
    text = format_research(res, show_times=False)
    assert text.index("Research BTC | tsmom") < text.index("Research BTC | donchian") \
        < text.index("OOS-Nutzung BTC") < text.index("Research ETH | tsmom") < text.index("OOS-Nutzung ETH")
    assert "4 Idee(n) (2 Symbol(e) x 2 Template(s)), Ziel pf" in text
    assert "davon auf OOS bewertet (Gate 3 erreicht): 2" in text
    assert "ACHTUNG Multiple Testing" not in text  # je Symbol nur 1 Idee auf OOS


def test_format_header():
    cfg = _cfg(templates=["tsmom"])
    text = research.format_header(cfg, ["tsmom"])
    text.encode("ascii")
    assert "=== Research (Gate 1-4): 1 Symbol(e) x 1 Template(s) ===" in text
    assert "1000 Permutationen" in text and "erste 100 Tage" in text and "mind. 20 Tage" in text
    assert "Gate 3         Training letzte 100 Tage, 30 Tage handeln, neu optimieren; bestanden bei WF-PF >= 1.10, " \
           "WF-Sharpe >= 0.50, Gesamtreturn > 0, >= 50 % profitable Folds" in text
    assert "Gate 4         200 Permutationen ab Walk-forward-Start (je Version kompletter Walk-forward), bestanden " \
           "bei p < 0.05 (OOS < 730 Tage) bzw. p < 0.01, Seed 54321, workers 1" in text
    assert "Gate 4 ist langsam" in text and "vor dem Schlafen starten" in text
    # kleine Test-Config (train_days 100) ist selbst eine SPEC-Abweichung -> genau diese Warnung
    assert "ACHTUNG nicht SPEC-konform: train_days 100 statt 1460" in text
    assert "Permutationen (SPEC" not in text
    cfg.perm2, cfg.perm4 = 100, 50
    warn = research.format_header(cfg, ["tsmom"])
    assert ("ACHTUNG nicht SPEC-konform: nur 100 Permutationen (SPEC: 1000); nur 50 Gate-4-Permutationen "
            "(SPEC: >= 200); train_days 100 statt 1460 (SPEC: 4 Jahre) - Ergebnisse nur als Demo/Test werten.") in warn


# ---------------------------------------------------------------------------
# End-to-End mit den echten Modulen gates + walkforward (kleine Daten)
# ---------------------------------------------------------------------------
def _real_chain_available() -> bool:
    try:
        from strategy_desk import gates, walkforward  # noqa: F401
    except ImportError:
        return False
    return hasattr(gates, "run_gates") and hasattr(walkforward, "gate3")


needs_chain = pytest.mark.skipif(not _real_chain_available(), reason="gates.run_gates/walkforward fehlen")


def _e2e_cfg(templates, workers=1, root=None):
    cfg = _cfg(train_days=365, wf_min=30, templates=templates, perm2=100, perm4=20, workers=workers)
    if root is not None:
        cfg.paths.root = root
    cfg.gates.chunk_size = 10
    return cfg.validate()


def _e2e_bars(seed=4):
    # edge 0.5, 365 + 120 Tage: seed 4 -> tsmom besteht alle 4 Gates (p2 = 1/101, p4 = 1/21),
    # ema_cross scheitert an Gate 1; seed 1 -> tsmom scheitert an Gate 3, donchian erreicht Gate 4
    return _bars(n=(365 + 120) * BPD, seed=seed, edge=0.5)


def _signature(res, gates_upto=4):
    out = []
    for r in res:
        gs = []
        for g in r.gates:
            if g.gate > gates_upto:
                continue
            pv = None if g.perm_values is None else np.asarray(g.perm_values).tolist()
            m = sorted((k, v) for k, v in g.metrics.items())
            gs.append((g.gate, g.passed, g.reason, m, g.p_value, pv, g.n_perm_done, g.early_stopped,
                       g.chosen_params))
            wf = getattr(g, "wf", None)
            if wf is not None:
                gs.append((wf.oos_returns.tolist(), [f.params for f in wf.folds], wf.value))
        out.append((r.template, r.verdict if gates_upto == 4 else None, r.reason if gates_upto == 4 else None, gs))
    return out


@needs_chain
def test_e2e_all_four_gates():
    cfg = _e2e_cfg(["tsmom", "ema_cross"])
    res = run_research("BTC", cfg, bars=_e2e_bars(), progress=False)
    t, e = res
    assert t.verdict == "bestanden (alle 4 Gates)" and t.passed_all
    assert [g.gate for g in t.gates] == [1, 2, 3, 4]
    g2, g3, g4 = t.gates[1], t.gates[2], t.gates[3]
    assert g2.n_perm_done == 100 and g2.p_value == pytest.approx(1 / 101)
    assert g3.wf is not None and g4.n_perm_done == 20
    assert g4.p_value == (1 + g4.metrics["hits"]) / 21.0
    assert g4.metrics["real"] == g3.wf.value and g4.metrics["alpha"] == 0.05
    assert t.reason.startswith("alle 4 Gates bestanden (Gate 2: p = 0.0099;")
    assert "ACHTUNG nicht SPEC-konform: nur 100 Permutationen (SPEC: 1000); nur 20 Gate-4-Permutationen" in t.reason
    assert e.verdict == "abgelehnt in Gate 1" and len(e.gates) == 1
    assert (t.oos_used, e.oos_used) == (True, False)
    assert t.oos_usage.count == 1 and t.oos_usage.templates == ["tsmom"]
    text = format_research(res, show_times=False)
    text.encode("ascii")
    for part in ("--- Gate 3: Walk-forward", "--- Gate 4: Walk-forward-Permutation", "Folds          4 |",
                 "p-Wert         0.0476 (bestanden bei p < 0.05)", "20 von 20 gerechnet",
                 "BTC    | tsmom     | bestanden (alle 4 Gates) |", "davon auf OOS bewertet (Gate 3 erreicht): 1"):
        assert part in text, part
    assert "ACHTUNG Multiple Testing" not in text
    # zweiter Lauf auf denselben OOS-Daten -> Warnung, gleiche Urteile
    again = run_research("BTC", _e2e_cfg(["tsmom", "ema_cross"]), bars=_e2e_bars(), progress=False)
    assert again[0].oos_usage.count == 2
    assert "ACHTUNG Multiple Testing: auf diesem OOS-Fenster wurden bereits 2 Ideen bewertet" in \
        format_research(again, show_times=False)
    assert _signature(again) == _signature(res)


@needs_chain
def test_e2e_rejected_in_gate3_counts_oos():
    cfg = _e2e_cfg(["tsmom"])
    res = run_research("BTC", cfg, bars=_e2e_bars(seed=1), progress=False)
    assert res[0].verdict == "abgelehnt in Gate 3" and [g.gate for g in res[0].gates] == [1, 2, 3]
    assert res[0].oos_used and res[0].oos_usage.count == 1
    text = format_research(res, show_times=False)
    assert "--- Gate 4: nicht ausgefuehrt (Gate 3 abgelehnt;" in text


@needs_chain
def test_e2e_templates_independent_and_gate12_blind_to_wf():
    bars = _e2e_bars(seed=1)
    both = run_research("BTC", _e2e_cfg(["donchian", "tsmom"]), bars=bars, progress=False)
    alone = run_research("BTC", _e2e_cfg(["tsmom"]), bars=bars, progress=False)
    assert [len(r.gates) for r in both] == [4, 3]  # donchian bis Gate 4, tsmom bis Gate 3 gerechnet
    assert _signature([both[1]]) == _signature(alone)  # Ergebnis haengt nicht von anderen Ideen ab
    # WF-Preise (inkl. close[D]) veraendern -> Gate 1 + 2 identisch (Gate 3/4 duerfen sich aendern)
    sp = split_dev_wf(bars, 365, 30)
    df = bars.df.copy()
    for col in ("open", "high", "low", "close"):
        vals = df[col].to_numpy(dtype=np.float64).copy()
        vals[sp.dev_end:] *= 0.6
        df[col] = vals
    other = Bars(df, "BTC", "4h", "synthetic")
    changed = run_research("BTC", _e2e_cfg(["tsmom"]), bars=other, progress=False, record_usage=False)
    assert _signature(changed, gates_upto=2) == _signature(alone, gates_upto=2)
    assert len(changed[0].gates) >= 3 and _signature(changed) != _signature(alone)


@needs_chain
def test_e2e_workers_identical(tmp_path):
    bars = _e2e_bars()
    r1 = run_research("BTC", _e2e_cfg(["tsmom"], workers=1, root=tmp_path / "w1"), bars=bars, progress=False)
    r2 = run_research("BTC", _e2e_cfg(["tsmom"], workers=2, root=tmp_path / "w2"), bars=bars, progress=False)
    assert [g.gate for g in r1[0].gates] == [1, 2, 3, 4] and r1[0].gates[3].n_perm_done == 20  # Pool gerechnet
    assert _signature(r1) == _signature(r2)
    assert format_research(r1, show_times=False) == format_research(r2, show_times=False)


# ---- Review 4b: OOS-Zaehler zaehlt vor Gate 3, auch wenn Gate 3/4 abbrechen; Teilergebnisse bleiben
def test_oos_counted_before_gate3_even_if_gate4_crashes(monkeypatch, tmp_path):
    from strategy_desk import gates as real_gates, oos_usage

    calls = {"on_oos": 0}

    def crashing_run_gates(full, split, template, cfg, progress=None, on_oos=None):
        g1 = _g1(True, "")
        g2 = types.SimpleNamespace(gate=2, passed=True, reason="", p_value=0.001, n_perm=100, n_perm_done=100,
                                   early_stopped=False, metrics={"hits": 0, "real": 1.2, "alpha": 0.01},
                                   seconds=1.0)
        on_oos()
        calls["on_oos"] += 1
        exc = RuntimeError("Worker abgestuerzt in Gate 4")
        exc.partial_results = [g1, g2]
        raise exc

    monkeypatch.setattr(real_gates, "run_gates", crashing_run_gates)
    cfg = _cfg(templates=["tsmom"])
    cfg.paths.root = tmp_path
    res = run_research("BTC", cfg, bars=_bars(), progress=False)
    assert calls["on_oos"] == 1
    assert res[0].verdict.startswith("fehler:") and res[0].oos_used
    assert [g.gate for g in res[0].gates] == [1, 2]  # fertige Gates nicht verworfen
    data = oos_usage.load_usage(oos_usage.usage_path(cfg))
    assert sum(v["count"] for v in data.values()) == 1


def test_run_gates_calls_on_oos_once_and_attaches_partial(monkeypatch):
    """Echte run_gates: on_oos genau einmal vor Gate 3; Ausnahme in Gate 4 traegt Gate 1-3."""
    from strategy_desk import gates, split as split_mod, data

    df = data.make_synthetic("4h", 3000, seed=4, edge=0.6)
    full = data.Bars(df, "PLANT", "4h", "synthetic")
    cfg = _cfg(templates=["tsmom"])
    cfg.gates.g1_min_pf = 0.0
    cfg.gates.g1_min_sharpe = -99.0
    cfg.gates.g1_min_trades = 1
    cfg.gates.g1_max_pf = 99.0
    cfg.gates.g1_max_sharpe = 99.0
    cfg.gates.g3_min_pf = 0.0
    cfg.gates.g3_min_sharpe = -99.0
    cfg.gates.g3_min_profitable_folds = 0.0
    cfg.sweep.min_frac_pf_gt_1 = 0.0
    cfg.sweep.min_plateau_ratio = 0.0
    cfg.perm2 = 100
    cfg.gates.g2_alpha = 0.99  # nur Testkette: Gate 2 soll sicher bestehen
    sp = split_mod.split_dev_wf(full, cfg.train_days, cfg.gates.wf_min_days)
    seen = []

    def boom(*a, **k):
        raise RuntimeError("gate4 kaputt")

    from strategy_desk import walkforward
    monkeypatch.setattr(walkforward, "gate3", boom)  # Abbruch beim ersten OOS-Zugriff
    with pytest.raises(RuntimeError) as ei:
        gates.run_gates(full, sp, "tsmom", cfg, progress=False, on_oos=lambda: seen.append(1))
    assert seen == [1]  # vor Gate 3 gezaehlt
    assert [g.gate for g in ei.value.partial_results] == [1, 2]
