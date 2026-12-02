"""Tests fuer research.py (Befehl research, Gate 1+2 je Symbol x Template, SPEC §6).

Teil 1 nutzt ein gefaktes gates-Modul (Spion): prueft Ablauf, Urteile, Fehlerbehandlung
und vor allem, dass run_gates_1_2 ausschliesslich das Entwicklungsfenster bekommt.
Teil 2 nutzt das echte gates-Modul auf kleinen synthetischen Daten (End-to-End).
"""
from __future__ import annotations

import sys
import types
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
import pytest

import strategy_desk
from strategy_desk import research, strategies
from strategy_desk.config import Config
from strategy_desk.data import Bars, make_synthetic
from strategy_desk.net import DataError
from strategy_desk.research import ResearchResult, format_research, run_research
from strategy_desk.split import dev_bars, split_dev_wf

BPD = 6  # Bars je Tag bei 4h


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


def _install_fake_gates(monkeypatch, behaviour):
    """Ersetzt strategy_desk.gates durch einen Spion; behaviour: Template-Name -> Liste oder Exception."""
    mod = types.ModuleType("strategy_desk.gates")
    mod.calls = []

    def run_gates_1_2(dev, template, cfg, progress=None):
        mod.calls.append({"dev": dev, "template": template.name, "progress": progress,
                          "df": dev.df.copy(), "cfg": cfg})
        out = behaviour.get(template.name, [_g1(False, "PF 1.08 < 1.15")])
        if isinstance(out, BaseException):
            raise out
        return list(out)

    mod.run_gates_1_2 = run_gates_1_2
    monkeypatch.setitem(sys.modules, "strategy_desk.gates", mod)
    monkeypatch.setattr(strategy_desk, "gates", mod, raising=False)
    return mod


def _cfg(train_days=100, wf_min=20, templates=None, **kw):
    cfg = Config()
    cfg.train_days = train_days
    cfg.gates.wf_min_days = wf_min
    cfg.research.templates = list(templates or [])
    for k, v in kw.items():
        setattr(cfg, k, v)
    return cfg.validate()


def _bars(n=(100 + 30) * BPD, seed=3, edge=None, symbol="BTC"):
    return Bars(make_synthetic("4h", n, seed, edge), symbol, "4h", "synthetic",
                {"notice": "Synthetische Testdaten", "cache": "generated"})


def _no_load(monkeypatch):
    from strategy_desk import data

    def boom(*a, **k):
        raise AssertionError("load_bars darf hier nicht aufgerufen werden")

    monkeypatch.setattr(data, "load_bars", boom)


# ---------------------------------------------------------------------------
# Ablauf und Urteile (gefaktes gates-Modul)
# ---------------------------------------------------------------------------
def test_verdicts_in_template_order(monkeypatch):
    fake = _install_fake_gates(monkeypatch, {
        "ema_cross": [_g1(), _g2(False, p=0.2, reason="p = 0.2000 >= alpha 0.01")],
        "donchian": [_g1(False, "PF 1.08 < 1.15; nur 12 Trades < 30")],
        "tsmom": [_g1(), _g2()],
    })
    bars = _bars()
    res = run_research("BTC", _cfg(templates=["ema_cross", "donchian", "tsmom"]), bars=bars, progress=False)
    assert [r.template for r in res] == ["ema_cross", "donchian", "tsmom"]  # nie nach Ergebnis sortiert
    assert [c["template"] for c in fake.calls] == ["ema_cross", "donchian", "tsmom"]
    v = {r.template: r for r in res}
    assert v["ema_cross"].verdict == "abgelehnt in Gate 2" and not v["ema_cross"].passed_all
    assert v["ema_cross"].reason == "p = 0.2000 >= alpha 0.01"
    assert v["donchian"].verdict == "abgelehnt in Gate 1"
    assert v["donchian"].reason == "PF 1.08 < 1.15; nur 12 Trades < 30"
    assert v["tsmom"].verdict == "bestanden bis Gate 2" and v["tsmom"].passed_all
    assert "p = 0.0040" in v["tsmom"].reason and "Phase 4b" in v["tsmom"].reason
    for r in res:
        assert isinstance(r, ResearchResult)
        assert r.symbol == "BTC" and r.objective == "pf" and r.tf == "4h" and r.source == "synthetic"
        assert r.edge == strategies.get(r.template).edge and r.who_loses == strategies.get(r.template).who_loses
        assert r.split is not None and r.split.n_dev == 100 * BPD
        assert r.started_utc.endswith("Z") and r.seconds >= 0.0
        assert r.notes == ["Synthetische Testdaten"]
        assert r.settings["train_days"] == 100 and r.settings["perm2"] == 1000
    assert all(c["progress"] is False for c in fake.calls)


def test_all_templates_by_default(monkeypatch):
    fake = _install_fake_gates(monkeypatch, {})
    res = run_research("BTC", _cfg(), bars=_bars(), progress=False)
    assert [r.template for r in res] == strategies.names()
    assert len(fake.calls) == len(strategies.names())
    assert all(r.verdict == "abgelehnt in Gate 1" for r in res)


def test_only_dev_window_reaches_gates(monkeypatch):
    """Spion: run_gates_1_2 bekommt je Template ein NEUES Bars-Objekt nur mit [0, D)."""
    fake = _install_fake_gates(monkeypatch, {})
    bars = _bars(edge=0.5)
    cfg = _cfg(templates=["tsmom", "donchian", "ema_cross"])
    res = run_research("BTC", cfg, bars=bars, progress=False)
    sp = split_dev_wf(bars, cfg.train_days, cfg.gates.wf_min_days)
    D = sp.dev_end
    assert res[0].split == sp
    devs = [c["dev"] for c in fake.calls]
    assert len({id(d) for d in devs}) == 3 and all(d is not bars for d in devs)
    for c in fake.calls:
        d = c["dev"]
        assert isinstance(d, Bars) and len(d) == D and d.meta["role"] == "dev"
        assert d.df.index[-1] == sp.dev_end_time and sp.wf_start_time not in d.df.index
        pd.testing.assert_frame_equal(c["df"], bars.df.iloc[:D])
        assert not np.shares_memory(d.df["close"].to_numpy(), bars.df["close"].to_numpy())
        assert c["cfg"] is cfg

    # Preise ab D (inkl. close[D]) veraendern -> exakt dieselben Eingaben fuer die Gates
    df = bars.df.copy()
    for col in ("open", "high", "low", "close"):
        vals = df[col].to_numpy(dtype=np.float64).copy()
        vals[D:] *= 1.7
        df[col] = vals
    other = Bars(df, "BTC", "4h", "synthetic")
    assert other.close[D] != bars.close[D]
    n_before = len(fake.calls)
    run_research("BTC", cfg, bars=other, progress=False)
    for a, b in zip(fake.calls[:n_before], fake.calls[n_before:]):
        pd.testing.assert_frame_equal(a["df"], b["df"])


def test_template_error_continues(monkeypatch):
    fake = _install_fake_gates(monkeypatch, {
        "ema_cross": RuntimeError("kaputt ä"),
        "donchian": DataError("Sweep: zu wenige Bars"),
        "tsmom": [_g1(), _g2()],
    })
    res = run_research("BTC", _cfg(templates=["ema_cross", "donchian", "tsmom"]), bars=_bars(), progress=False)
    assert [c["template"] for c in fake.calls] == ["ema_cross", "donchian", "tsmom"]
    assert res[0].verdict == "fehler: RuntimeError: kaputt ä" and res[0].is_error
    assert res[0].gates == [] and not res[0].passed_all and res[0].split is not None
    assert res[1].verdict == "fehler: Sweep: zu wenige Bars"
    assert res[2].verdict == "bestanden bis Gate 2"
    text = format_research(res, show_times=False)
    text.encode("ascii")
    assert "kaputt ae" in text and "fehler: 2" in text


def test_incomplete_or_empty_gate_lists_are_errors(monkeypatch):
    _install_fake_gates(monkeypatch, {"tsmom": [_g1()], "donchian": []})
    res = run_research("BTC", _cfg(templates=["tsmom", "donchian"]), bars=_bars(), progress=False)
    assert res[0].verdict.startswith("fehler: Gate 1+2 unvollstaendig")
    assert res[1].verdict == "fehler: keine Gate-Ergebnisse"


def test_failed_gate_without_reason_gets_text(monkeypatch):
    _install_fake_gates(monkeypatch, {"tsmom": [_g1(), _g2(False, reason="")]})
    res = run_research("BTC", _cfg(templates=["tsmom"]), bars=_bars(), progress=False)
    assert res[0].verdict == "abgelehnt in Gate 2" and res[0].reason == "Gate 2 nicht bestanden"


def test_insufficient_data_too_short(monkeypatch):
    fake = _install_fake_gates(monkeypatch, {})
    logs: List[str] = []
    res = run_research("BTC", _cfg(templates=["tsmom", "donchian"]), bars=_bars(n=80 * BPD),
                       progress=False, log=logs.append)
    assert fake.calls == []
    assert [r.template for r in res] == ["tsmom", "donchian"]
    for r in res:
        assert r.verdict == "insufficient_data" and not r.passed_all
        assert r.split is None and r.gates == [] and r.reason.startswith("insufficient_data:")
        assert r.n_bars == 80 * BPD and r.data_start is not None
    assert logs and "insufficient_data" in logs[0]
    text = format_research(res, show_times=False)
    assert "Aufteilung     nicht moeglich" in text and "insufficient_data: 2" in text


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
    res = run_research("eth", cfg, progress=False)
    assert calls == [("eth", cfg)] and res[0].symbol == "ETH"


def test_load_error_propagates(monkeypatch):
    from strategy_desk import data

    _install_fake_gates(monkeypatch, {})

    def load_bars(sym, cfg):
        raise DataError("keine Daten fuer XXX (URL https://x, HTTP-Status 404)")

    monkeypatch.setattr(data, "load_bars", load_bars)
    with pytest.raises(DataError, match="HTTP-Status 404"):
        run_research("XXX", _cfg(templates=["tsmom"]), progress=False)


def test_log_callback(monkeypatch):
    _install_fake_gates(monkeypatch, {})
    logs: List[str] = []
    run_research("BTC", _cfg(templates=["tsmom", "donchian"]), bars=_bars(), progress=False, log=logs.append)
    assert len(logs) == 2 and logs[0].startswith("[BTC 1/2] tsmom") and "Entwicklungsfenster" in logs[0]


# ---------------------------------------------------------------------------
# Ausgabe
# ---------------------------------------------------------------------------
def _results(monkeypatch, **gate_kw):
    _install_fake_gates(monkeypatch, {
        "ema_cross": [_g1(), _g2(False, p=0.0123, done=150, n=1000, hits=1, early=True,
                                 reason="p >= 0.0123 nach 150 von 1000 Permutationen - nicht mehr bestehbar")],
        "donchian": [_g1(False, "Sharpe 0.52 < 0.80")],
        "tsmom": [_g1(), _g2()],
    })
    return run_research("BTC", _cfg(templates=["ema_cross", "donchian", "tsmom"]), bars=_bars(), progress=False)


def test_format_research_content(monkeypatch):
    res = _results(monkeypatch)
    text = format_research(res)
    text.encode("ascii")
    assert text.count("=== Research BTC |") == 3
    assert "=== Research BTC | tsmom | Ziel pf ===" in text
    assert "Hinweis BTC: Synthetische Testdaten" in text and text.count("Synthetische Testdaten") == 1
    for label in ("Edge", "Wer verliert", "Daten", "Entwicklung", "Walk-forward", "Urteil", "Grund"):
        assert "\n%s " % label in text, label
    assert strategies.get("tsmom").edge[:40] in text
    assert "600 Bars -> Gate 1+2" in text and "100.0 Tage" in text
    assert "Gate 3+4 (Phase 4b, hier nicht gelesen)" in text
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
    # Gate 1 abgelehnt -> Gate 2 nicht ausgefuehrt
    assert "Gate 2: nicht ausgefuehrt (Gate 1 abgelehnt" in text
    assert "ABGELEHNT - Sharpe 0.52 < 0.80" in text
    # Zusammenfassung
    assert "Symbol | Template  | Urteil               | Grund" in text
    assert "BTC    | ema_cross | abgelehnt in Gate 2  | p >= 0.0123" in text
    assert "BTC    | donchian  | abgelehnt in Gate 1  | Sharpe 0.52 < 0.80" in text
    assert "BTC    | tsmom     | bestanden bis Gate 2 | Gate 1 und Gate 2 bestanden" in text
    assert "Bestanden bis Gate 2: 1 von 3 | abgelehnt: 2 | insufficient_data: 0 | fehler: 0" in text
    assert text.rstrip().endswith("Hinweis: Walk-forward (Gate 3+4) folgt in Phase 4b.")
    assert "Laufzeit" in text and "Start (UTC)" in text


def test_format_deterministic_and_times_hideable(monkeypatch):
    res = _results(monkeypatch)
    a = format_research(res, show_times=False)
    assert a == format_research(res, show_times=False)
    assert "Laufzeit" not in a and "Start (UTC)" not in a
    for r in res:
        r.seconds += 99.0
        r.started_utc = "1999-01-01T00:00:00Z"
        for g in r.gates:
            g.seconds += 5.0
    assert format_research(res, show_times=False) == a
    assert format_research(res, show_times=True) != a


def test_format_robust_against_missing_values(monkeypatch):
    g1 = FakeGate(gate=1, name="x", passed=False, reason="", metrics={"pf": float("nan"), "sharpe": None})
    _install_fake_gates(monkeypatch, {"tsmom": [g1]})
    res = run_research("BTC", _cfg(templates=["tsmom"]), bars=_bars(), progress=False)
    text = format_research(res)
    text.encode("ascii")
    assert "PF n/a | Sharpe n/a | Trades n/a" in text and "Plateau        n/a" in text
    assert "ABGELEHNT - ohne Grund" in text


def test_format_empty_and_multi_symbol(monkeypatch):
    assert "Keine Ergebnisse." in format_research([])
    _install_fake_gates(monkeypatch, {"tsmom": [_g1(), _g2()]})
    cfg = _cfg(templates=["tsmom", "donchian"])
    res = run_research("BTC", cfg, bars=_bars(), progress=False) + \
        run_research("ETH", cfg, bars=_bars(symbol="ETH", seed=4), progress=False)
    text = format_research(res, show_times=False)
    assert text.index("Research BTC | tsmom") < text.index("Research BTC | donchian") \
        < text.index("Research ETH | tsmom")
    assert "4 Kombination(en) (2 Symbol(e) x 2 Template(s)), Ziel pf" in text


def test_format_header():
    cfg = _cfg(templates=["tsmom"])
    text = research.format_header(cfg, ["tsmom"])
    text.encode("ascii")
    assert "1 Symbol(e) x 1 Template(s)" in text and "1000 Permutationen" in text
    assert "erste 100 Tage" in text and "mind. 20 Tage" in text


# ---------------------------------------------------------------------------
# End-to-End mit dem echten gates-Modul (kleine Daten, wenige Permutationen)
# ---------------------------------------------------------------------------
def _e2e_cfg(templates, workers=1):
    cfg = _cfg(train_days=365, wf_min=30, templates=templates, perm2=19, workers=workers)
    cfg.gates.g2_alpha = 0.1     # 1/(1+19) = 0.05 < 0.1 -> bestehbar
    cfg.gates.chunk_size = 10
    return cfg.validate()


def _e2e_bars(seed=3):
    # edge 0.5, seed 3: tsmom, donchian und ema_cross bestehen Gate 1 -> Gate 2 wird gerechnet
    return _bars(n=(365 + 40) * BPD, seed=seed, edge=0.5)


def _signature(res):
    out = []
    for r in res:
        gs = []
        for g in r.gates:
            pv = None if g.perm_values is None else np.asarray(g.perm_values).tolist()
            gs.append((g.gate, g.passed, g.reason, sorted(g.metrics.items()), g.p_value, pv,
                       g.n_perm_done, g.early_stopped, g.chosen_params))
        out.append((r.template, r.verdict, r.reason, gs))
    return out


def test_e2e_real_gates_research():
    pytest.importorskip("strategy_desk.gates")
    res = run_research("BTC", _e2e_cfg(["tsmom", "donchian", "rsi_revert"]), bars=_e2e_bars(4),
                       progress=False)
    assert [r.template for r in res] == ["tsmom", "donchian", "rsi_revert"]
    for r in res:
        assert r.verdict in ("bestanden bis Gate 2", "abgelehnt in Gate 1", "abgelehnt in Gate 2"), r.verdict
        assert r.gates and r.gates[0].gate == 1
        assert len(r.gates) == (2 if r.gates[0].passed else 1)
        assert r.passed_all == (r.verdict == "bestanden bis Gate 2")
        if len(r.gates) == 2:
            assert r.gates[1].chosen_params == r.gates[0].chosen_params
    text = format_research(res, show_times=False)
    text.encode("ascii")
    assert "Hinweis: Walk-forward (Gate 3+4) folgt in Phase 4b." in text


def test_e2e_templates_independent_and_wf_invisible():
    pytest.importorskip("strategy_desk.gates")
    bars = _e2e_bars()
    both = run_research("BTC", _e2e_cfg(["donchian", "tsmom"]), bars=bars, progress=False)
    alone = run_research("BTC", _e2e_cfg(["tsmom"]), bars=bars, progress=False)
    assert [len(r.gates) for r in both] == [2, 2]  # beide bis Gate 2 gerechnet
    assert _signature([both[1]]) == _signature(alone)  # Ergebnis haengt nicht von anderen Ideen ab
    # WF-Preise (inkl. close[D]) veraendern -> Gate 1 + 2 identisch
    sp = split_dev_wf(bars, 365, 30)
    df = bars.df.copy()
    for col in ("open", "high", "low", "close"):
        vals = df[col].to_numpy(dtype=np.float64).copy()
        vals[sp.dev_end:] *= 0.6
        df[col] = vals
    other = Bars(df, "BTC", "4h", "synthetic")
    assert _signature(run_research("BTC", _e2e_cfg(["donchian", "tsmom"]), bars=other, progress=False)) \
        == _signature(both)
    assert len(dev_bars(bars, sp)) == sp.dev_end


def test_e2e_workers_identical():
    pytest.importorskip("strategy_desk.gates")
    bars = _e2e_bars()
    r1 = run_research("BTC", _e2e_cfg(["tsmom"], workers=1), bars=bars, progress=False)
    r2 = run_research("BTC", _e2e_cfg(["tsmom"], workers=2), bars=bars, progress=False)
    assert len(r1[0].gates) == 2 and r1[0].gates[1].n_perm_done == 19  # Gate 2 voll gerechnet (Pool)
    assert _signature(r1) == _signature(r2)
    assert format_research(r1, show_times=False).replace("workers 1", "") == \
        format_research(r2, show_times=False).replace("workers 2", "")
