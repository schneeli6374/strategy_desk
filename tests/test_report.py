"""Tests fuer report.py: results.jsonl Schema v1 (SPEC §7)."""
from __future__ import annotations

import json
import math
import re

import numpy as np
import pandas as pd
import pytest

from strategy_desk import __version__, report
from strategy_desk.config import Config
from strategy_desk.data import Bars, make_synthetic
from strategy_desk.gates import GateResult
from strategy_desk.net import DataError
from strategy_desk.oos_usage import UsageState
from strategy_desk.research import ResearchResult, run_research
from strategy_desk.walkforward import Fold, WFResult

BPD = 6  # Bars je Tag bei 4h
ISO_RE = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z$")


def _cfg(root, templates):
    cfg = Config()
    cfg.paths.root = root
    cfg.train_days = 200
    cfg.gates.wf_min_days = 20
    cfg.gates.wf_step_days = 30
    cfg.perm2 = 100
    cfg.perm4 = 20
    cfg.gates.g1_min_trades = 5
    cfg.gates.g1_max_pf = 50.0
    cfg.gates.g1_max_sharpe = 50.0
    cfg.research.templates = list(templates)
    return cfg.validate()


def _bars(symbol, n, seed, edge):
    return Bars(make_synthetic("4h", n, seed, edge), symbol, "4h", "synthetic", {"notice": "Synthetische Testdaten"})


@pytest.fixture(scope="module")
def real(tmp_path_factory):
    """Echte ResearchResults: BTC (2x alle 4 Gates, Gate 1, Gate 2), ETH (Gate 3), SOL (insufficient_data)."""
    root = tmp_path_factory.mktemp("root")
    cfg = _cfg(root, ["donchian", "tsmom", "rsi_revert", "ema_cross"])
    res = run_research("BTC", cfg, bars=_bars("BTC", 500 * BPD, 1, 0.6), progress=False, record_usage=False)
    cfg.research.templates = ["tsmom"]
    res += run_research("ETH", cfg, bars=_bars("ETH", 500 * BPD, 1, 0.3), progress=False, record_usage=False)
    res += run_research("SOL", cfg, bars=_bars("SOL", 100 * BPD, 2, None), progress=False, record_usage=False)
    return cfg, res


def _fresh_cfg(tmp_path, real):
    cfg, _ = real
    cfg.paths.root = tmp_path
    return cfg


def _verdicts(res):
    return [(r.symbol, r.template, r.verdict) for r in res]


def test_real_results_cover_cases(real):
    v = [x[2] for x in _verdicts(real[1])]
    assert v.count("bestanden (alle 4 Gates)") >= 1
    assert "abgelehnt in Gate 1" in v and "abgelehnt in Gate 3" in v and "insufficient_data" in v


def test_roundtrip_serialize_append_load(tmp_path, real):
    cfg = _fresh_cfg(tmp_path, real)
    res = real[1]
    path = report.write_run(cfg, res, {"started_utc": "2026-12-02T03:04:05Z", "command": "research"})
    assert path == tmp_path / "results" / "2026-12-02" / "results.jsonl"
    lines = path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == len(res) + 1
    assert json.loads(lines[-1])["type"] == "run"  # run-Zeile NACH den idea-Zeilen
    runs, ideas = report.load_jsonl(path)
    run, sel = report.select_run(runs, ideas)
    for k in report.RUN_REQUIRED:
        assert k in run
    assert run["schema"] == 1 and run["n_ideas"] == len(res)
    assert run["n_ideas_oos"] == sum(1 for r in res if r.oos_used) > 0
    assert run["started_utc"] == "2026-12-02T03:04:05Z" and ISO_RE.match(run["finished_utc"])
    assert re.match(r"^20261202T030405Z-[0-9a-f]{6}$", run["run_id"])
    assert run["symbols"] == ["BTC", "ETH", "SOL"] and run["version"] == __version__
    assert run["settings"]["perm2"] == 100 and run["settings"]["gates"]["wf_step_days"] == 30
    assert any("Permutationen" in w for w in run["spec_warnings"])
    assert [(i["symbol"], i["template"], i["verdict"]) for i in sel] == _verdicts(res)
    for i, r in zip(sel, res):
        for k in report.IDEA_REQUIRED:
            assert k in i
        assert i == report.serialize_result(r, run["run_id"])  # gleiche Werte nach dem Roundtrip
        assert i["run_id"] == run["run_id"] and ISO_RE.match(i["started_utc"])
        assert ISO_RE.match(i["data_start"]) and ISO_RE.match(i["data_end"])
        assert len(i["gates"]) == len(r.gates)
    # Typen und Inhalte einer bestandenen Idee
    ok = next(i for i in sel if i["passed_all"])
    assert [g["gate"] for g in ok["gates"]] == [1, 2, 3, 4] and all(g["passed"] for g in ok["gates"])
    sw = ok["gates"][0]["sweep"]
    assert len(sw["metric_grid"]) == int(np.prod(sw["shape"])) == len(sw["pf_grid"]) == len(sw["smoothed"])
    assert sw["axis_names"] == list(ok["gates"][0]["chosen_params"].keys())
    assert [len(sw["axes"][n]) for n in sw["axis_names"]] == sw["shape"]
    assert isinstance(sw["chosen_idx"], int) and isinstance(sw["peak_idx"], int)
    g2, g3, g4 = ok["gates"][1:]
    assert g2["alpha"] == 0.01 and isinstance(g2["p_value"], float) and len(g2["perm_values"]) == g2["n_perm_done"]
    assert g4["alpha"] == 0.05 and len(g4["perm_values"]) == g4["n_perm_done"]
    assert all(isinstance(v, float) for v in g2["perm_values"])
    wf = g3["wf"]
    assert wf is not None and len(wf["folds"]) >= 1 and ISO_RE.match(wf["folds"][0]["oos_start_time"])
    eq = wf["equity"]
    assert len(eq["times"]) == len(eq["values"]) <= report.MAX_EQUITY_POINTS
    assert eq["values"][0] == 1.0 and eq["times"][0] == wf["folds"][0]["oos_start_time"]
    assert math.isclose(eq["values"][-1], math.exp(wf["stats"]["total_log_return"]), rel_tol=1e-9)
    assert all(ISO_RE.match(t) for t in eq["times"]) and eq["times"] == sorted(eq["times"])
    assert ISO_RE.match(ok["split"]["wf_start_time"]) and isinstance(ok["split"]["n_dev"], int)
    # insufficient_data: gates [] und split null
    ins = next(i for i in sel if i["verdict"] == "insufficient_data")
    assert ins["gates"] == [] and ins["split"] is None and ins["reason"]
    rej3 = next(i for i in sel if i["verdict"] == "abgelehnt in Gate 3")
    assert rej3["gates"][-1]["gate"] == 3 and rej3["gates"][-1]["passed"] is False and rej3["oos_used"] is True


def test_append_two_runs_keeps_old_lines(tmp_path, real):
    cfg = _fresh_cfg(tmp_path, real)
    res = real[1]
    p1 = report.write_run(cfg, res[:2], {"started_utc": "2026-12-02T01:00:00Z"})
    before = p1.read_bytes()
    p2 = report.write_run(cfg, res[2:], {"started_utc": "2026-12-02T23:59:59Z"})
    assert p1 == p2
    after = p2.read_bytes()
    assert after.startswith(before) and len(after) > len(before)  # nur angehaengt
    runs, ideas = report.load_jsonl(p2)
    assert len(runs) == 2 and len(ideas) == len(res)
    last, li = report.select_run(runs, ideas)
    assert last["run_id"] == runs[1]["run_id"] and len(li) == len(res) - 2
    first, fi = report.select_run(runs, ideas, run_id=runs[0]["run_id"])
    assert first["n_ideas"] == 2 and [i["template"] for i in fi] == [r.template for r in res[:2]]
    # anderer UTC-Tag -> anderer Ordner
    p3 = report.write_run(cfg, res[:1], {"started_utc": "2026-12-03T00:00:00+00:00"})
    assert p3.parent.name == "2026-12-03"


def test_broken_line_reports_line_number(tmp_path, real):
    cfg = _fresh_cfg(tmp_path, real)
    p = report.write_run(cfg, real[1][:2], {"started_utc": "2026-12-02T01:00:00Z"})
    n = len(p.read_text(encoding="utf-8").splitlines())
    with p.open("a", encoding="utf-8", newline="\n") as fh:
        fh.write('{"type": "idea", "run_id": "x", "sym')  # abgebrochener Schreibvorgang
    with pytest.raises(DataError, match=r"Zeile %d\b" % (n + 1)):
        report.load_jsonl(p)
    # Anhaengen beginnt auf neuer Zeile; die kaputte Zeile bleibt unveraendert und wird gemeldet
    report.append_jsonl(p, [{"type": "run"}])
    text = p.read_text(encoding="utf-8").splitlines()
    assert text[n] == '{"type": "idea", "run_id": "x", "sym' and text[n + 1] == '{"type":"run"}'
    with pytest.raises(DataError, match=r"Zeile %d\b" % (n + 1)):
        report.load_jsonl(p)


@pytest.mark.parametrize("line, pattern", [
    ('{"type":"run","schema":2,"run_id":"a","started_utc":"x","n_ideas":0,"n_ideas_oos":0,"settings":{}}',
     "unbekanntes schema"),
    ('{"type":"run","run_id":"a"}', "Pflichtfeld"),
    ('{"type":"idea","run_id":"a","symbol":"BTC","template":"t","verdict":"v","reason":"r"}', "gates"),
    ('{"type":"other"}', "unbekannter Zeilentyp"),
    ('[1, 2]', "unbekannter Zeilentyp"),
    ('NaN', "kein gueltiges JSON"),
    ('{"type":"idea","run_id":"a","symbol":"B","template":"t","verdict":"v","reason":NaN,"gates":[]}',
     "kein gueltiges JSON"),
])
def test_invalid_lines(tmp_path, line, pattern):
    p = tmp_path / "results.jsonl"
    good = report.dumps({"type": "idea", "run_id": "a", "symbol": "BTC", "template": "t",
                         "verdict": "v", "reason": "r", "gates": []})
    p.write_text(good + "\n\n" + line + "\n", encoding="utf-8")
    with pytest.raises(DataError, match=r"Zeile 3: .*%s" % pattern):
        report.load_jsonl(p)


def test_missing_file(tmp_path):
    with pytest.raises(DataError, match="nicht gefunden"):
        report.load_jsonl(tmp_path / "nope.jsonl")


def _fake_gate(**kw):
    base = dict(gate=2, name="Permutation", passed=False, reason="p zu gross",
                metrics={"real": np.float64("nan"), "pf": np.float32(1.5), "inf": float("inf"),
                         "n": np.int64(7), "ok": np.bool_(True), "arr": np.array([1.0, np.nan]),
                         "t": pd.Timestamp("2024-01-01 04:00"), "alpha": 0.01, "p_value": 0.5},
                p_value=None, perm_values=np.array([1.0, np.nan, -np.inf, 2.0]), n_perm=100,
                n_perm_done=4, early_stopped=True, chosen_params={"n": np.int64(20)}, seconds=np.float64(0.25))
    base.update(kw)
    return GateResult(**base)


def test_nan_inf_numpy_to_json(tmp_path):
    d = report.serialize_gate(_fake_gate())
    line = report.dumps(d)
    assert "NaN" not in line and "Infinity" not in line
    back = json.loads(line)
    m = back["metrics"]
    assert m["real"] is None and m["inf"] is None and m["pf"] == 1.5 and m["n"] == 7 and m["ok"] is True
    assert m["arr"] == [1.0, None] and m["t"] == "2024-01-01T04:00:00Z"
    assert back["perm_values"] == [1.0, None, None, 2.0]
    assert back["p_value"] == 0.5 and back["alpha"] == 0.01  # p aus metrics, alpha aus metrics
    assert back["perm_partial"] is True and back["early_stopped"] is True and back["n_perm_done"] == 4
    assert back["chosen_params"] == {"n": 20} and back["sweep"] is None and back["wf"] is None
    assert type(back["seconds"]) is float
    # dumps lehnt nichts ab, auch nicht verschachtelt
    assert json.loads(report.dumps({"type": "x", "v": [np.float32("nan"), {"a": np.inf}]}))["v"] == [None, {"a": None}]


def test_perm_partial_flags():
    full = report.serialize_gate(_fake_gate(perm_values=np.arange(100.0), n_perm_done=100, early_stopped=False))
    assert full["perm_partial"] is False and len(full["perm_values"]) == 100
    none = report.serialize_gate(_fake_gate(perm_values=None, n_perm_done=0, early_stopped=False))
    assert none["perm_partial"] is False and none["perm_values"] is None
    short = report.serialize_gate(_fake_gate(perm_values=np.arange(50.0), n_perm_done=50, early_stopped=False))
    assert short["perm_partial"] is True


def _wf(n, tf_hours=4):
    times = pd.date_range("2024-01-01", periods=n, freq="%dh" % tf_hours, tz="UTC")
    r = np.random.default_rng(0).normal(0.0, 0.01, n)
    fold = Fold(k=0, a=0, b=10, e=10 + n, train_start_time=times[0] - pd.Timedelta(days=10),
                train_end_time=times[0] - pd.Timedelta(hours=4), oos_start_time=times[0], oos_end_time=times[-1],
                n_train_returns=60, n_oos=n, params={"n": 20}, chosen_idx=1, plateau_ok=True,
                value_train=1.2, oos_return=float(np.expm1(r.sum())), oos_log_return=float(r.sum()),
                oos_pf=float("nan"), oos_sharpe=1.0, n_trades=3, profitable=bool(r.sum() > 0))
    return WFResult(template="t", objective="pf", D=10, folds=[fold], dropped_last=False, oos_returns=r,
                    oos_positions=np.ones(n), oos_times=times, stats={"pf": np.float64(1.1), "n_bars": np.int64(n)},
                    value=1.1, oos_days=n / 6.0), r, times


def test_equity_thinning_deterministic():
    wf, r, times = _wf(2000)
    a = report.serialize_wf(wf, "4h")
    b = report.serialize_wf(wf, "4h")
    assert a == b
    eq = a["equity"]
    assert len(eq["times"]) == len(eq["values"]) == report.MAX_EQUITY_POINTS
    assert eq["values"][0] == 1.0 and eq["times"][0] == "2024-01-01T00:00:00Z"
    assert math.isclose(eq["values"][-1], math.exp(r.sum()), rel_tol=1e-12)
    assert eq["times"][-1] == report.iso_utc(times[-1] + pd.Timedelta(hours=4))  # Ende der letzten OOS-Bar
    assert eq["times"] == sorted(set(eq["times"]))
    assert a["folds"][0]["oos_pf"] is None and a["stats"] == {"pf": 1.1, "n_bars": 2000}
    assert set(a["folds"][0]) == {"k", "oos_start_time", "oos_end_time", "train_start_time", "train_end_time",
                                  "n_oos", "params", "oos_return", "oos_pf", "oos_sharpe", "n_trades",
                                  "profitable", "plateau_ok"}
    small, r2, _ = _wf(50)
    eq2 = report.serialize_wf(small, "")["equity"]  # ohne tf: Bar-Laenge aus den Zeiten
    assert len(eq2["values"]) == 51 and eq2["times"][1] == "2024-01-01T04:00:00Z"
    assert np.allclose(eq2["values"][1:], np.exp(np.cumsum(r2)))


def test_thin_indices():
    assert report.thin_indices(0) == [] and report.thin_indices(1) == [0]
    assert report.thin_indices(600) == list(range(600))
    for n in (601, 1000, 1801, 123457):
        idx = report.thin_indices(n)
        assert len(idx) <= 600 and idx[0] == 0 and idx[-1] == n - 1 and idx == sorted(set(idx))
        assert idx == report.thin_indices(n)


def _result(verdict, gates, **kw):
    base = dict(symbol="BTC", template="tpl<&>", objective="pf", split=None, gates=gates, passed_all=False,
                verdict=verdict, reason="Grund", edge="e", who_loses="w", started_utc="2026-12-02T10:00:00Z",
                seconds=1.5, tf="4h", source="synthetic", n_bars=0)
    base.update(kw)
    return ResearchResult(**base)


def test_artificial_error_insufficient_early_stopped(tmp_path, real):
    cfg = _fresh_cfg(tmp_path, real)
    g1 = real[1][0].gates[0]
    wf, _, _ = _wf(30)
    usage = UsageState(key="synthetic|BTC|4h|a|b", source="synthetic", symbol="BTC", tf="4h", wf_start="a",
                       wf_end="b", count=3, templates=["x"], overlap_count=4, overlap_windows=2,
                       path=tmp_path / "state" / "oos_usage.json")
    res = [
        _result("fehler: ValueError: kaputt", [g1], reason="ValueError: kaputt"),
        _result("fehler: keine Gate-Ergebnisse", []),
        _result("insufficient_data", [], reason="zu wenig Daten", data_start=pd.Timestamp("2024-01-01", tz="UTC")),
        _result("abgelehnt in Gate 4", [g1, _fake_gate(gate=4, name="WF-Permutation", wf=wf)], oos_used=True,
                oos_usage=usage),
    ]
    p = report.write_run(cfg, res, {"symbols": ["BTC"], "templates": ["tpl<&>"], "finished_utc": None,
                                    "run_id": "20261202T100000Z-abcdef"})
    runs, ideas = report.load_jsonl(p)
    run, sel = report.select_run(runs, ideas, "20261202T100000Z-abcdef")
    assert run["n_ideas"] == 4 and run["n_ideas_oos"] == 1
    assert run["multiple_testing"] == {"synthetic|BTC|4h|a|b": 3}
    assert run["started_utc"] == "2026-12-02T10:00:00Z" and run["templates"] == ["tpl<&>"]
    assert [len(i["gates"]) for i in sel] == [1, 0, 0, 2]
    assert sel[0]["gates"][0]["sweep"] is not None and sel[0]["verdict"].startswith("fehler: ")
    assert sel[2]["data_start"] == "2024-01-01T00:00:00Z" and sel[2]["data_end"] is None
    g4 = sel[3]["gates"][1]
    assert g4["perm_partial"] is True and g4["wf"]["equity"]["values"][0] == 1.0
    assert sel[3]["oos_usage"]["count"] == 3 and "path" not in sel[3]["oos_usage"]
    assert sel[0]["template"] == "tpl<&>"  # keine Escapes im Log


def test_select_run_errors_and_orphans():
    ideas = [{"run_id": "a", "x": 1}, {"run_id": "orphan"}, {"run_id": "b"}]
    runs = [{"run_id": "a"}, {"run_id": "b"}]
    run, sel = report.select_run(runs, ideas)
    assert run["run_id"] == "b" and sel == [{"run_id": "b"}]
    assert report.select_run(runs, ideas, "a")[1] == [{"run_id": "a", "x": 1}]
    with pytest.raises(DataError, match="nicht gefunden"):
        report.select_run(runs, ideas, "zzz")
    with pytest.raises(DataError, match="keine vollstaendige"):
        report.select_run([], ideas)


def test_validate_idea():
    good = {"type": "idea", "run_id": "a", "symbol": "BTC", "template": "t", "verdict": "v", "reason": "r",
            "gates": [{"gate": 1}]}
    assert report.validate_idea(good) is good
    for k in report.IDEA_REQUIRED:
        bad = dict(good)
        del bad[k]
        with pytest.raises(DataError, match=k):
            report.validate_idea(bad)
    with pytest.raises(DataError):
        report.validate_idea(dict(good, gates=[{"gate": "1"}]))
    with pytest.raises(DataError):
        report.validate_idea(dict(good, symbol=None))


def test_run_id_results_dir_iso(tmp_path):
    rid = report.new_run_id(pd.Timestamp("2026-12-02 23:59:58", tz="Europe/Berlin"))
    assert re.match(r"^20261202T225958Z-[0-9a-f]{6}$", rid)
    assert re.match(r"^\d{8}T\d{6}Z-[0-9a-f]{6}$", report.new_run_id())
    cfg = Config()
    cfg.paths.root = tmp_path
    assert report.results_dir(cfg, "2026-12-03T00:30:00+02:00") == tmp_path / "results" / "2026-12-02"
    assert report.iso_utc(pd.NaT) is None and report.iso_utc(None) is None
    assert report.iso_utc(np.datetime64("2024-05-01T12:00")) == "2024-05-01T12:00:00Z"
    assert report.iso_utc("kein Datum") == "kein Datum"
