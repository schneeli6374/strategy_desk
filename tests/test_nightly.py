"""Tests fuer nightly.py (Befehl nightly, SPEC §8) und state/desk.json.

Schnelle Tests faken gates.run_gates (bestandene oder abgelehnte Kette) und data.load_bars;
ein End-to-End-Test rechnet die echte Kette auf kleinen synthetischen Daten mit der
eingebauten Ideenliste (kein ANTHROPIC_API_KEY, kein Netz).
"""
from __future__ import annotations

import json
import os
import sys
import types

import pytest

from strategy_desk import cli, data, gates, nightly, research, strategies
from strategy_desk.config import Config
from strategy_desk.data import Bars, make_synthetic
from strategy_desk.net import DataError

BPD = 6


@pytest.fixture(autouse=True)
def _no_key(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("DESK_MODEL", raising=False)


def _cfg(root, symbols=("BTC",), source="synthetic", perm2=100, perm4=20):
    cfg = Config()
    cfg.paths.root = root
    cfg.data.source = source
    cfg.data.symbols = list(symbols)
    cfg.train_days = 365
    cfg.gates.wf_min_days = 30
    cfg.perm2, cfg.perm4 = perm2, perm4
    return cfg.validate()


def _bars(symbol="BTC", seed=4, days=365 + 120):
    return Bars(make_synthetic("4h", days * BPD, seed, 0.5), symbol, "4h", "synthetic", {})


def _fake_loader(monkeypatch, fail=()):
    def load_bars(sym, cfg):
        if sym in fail:
            raise DataError("Abruf fehlgeschlagen: https://example.invalid HTTP 500")
        return _bars(sym)
    monkeypatch.setattr(data, "load_bars", load_bars)


def _gate(n, passed=True, params=None, wf=None, p=None, alpha=None):
    m = {"alpha": alpha} if alpha is not None else {}
    if n == 3:
        m.update(pf=1.4, sharpe=1.2, total_return=0.3)
    return gates.GateResult(gate=n, name="G%d" % n, passed=passed, reason="" if passed else "zu schwach",
                            metrics=m, p_value=p, chosen_params=params, wf=wf)


def _fake_gates(monkeypatch, passing=lambda tpl: True, calls=None):
    wf = types.SimpleNamespace(stats={"mean": 0.001, "std": 0.02, "max_drawdown": 0.1, "n_bars": 720,
                                      "pf": 1.4, "sharpe": 1.2, "total_return": 0.3}, oos_days=120.0)

    def run_gates(full, split, template, cfg, progress=None, on_oos=None):
        if calls is not None:
            calls.append((full.symbol, template.name))
        params = dict(template.defaults)
        if not passing(template):
            return [_gate(1, False)]
        if on_oos:
            on_oos()
        return [_gate(1, params=params), _gate(2, params=params, p=0.001, alpha=0.01),
                _gate(3, params=params, wf=wf), _gate(4, params=params, wf=wf, p=0.01, alpha=0.05)]
    monkeypatch.setattr(gates, "run_gates", run_gates)


def _run(cfg, **kw):
    lines = []
    kw.setdefault("n_ideas", 2)
    kw.setdefault("allow_nonspec", True)
    res = nightly.run_nightly(cfg, log=lines.append, progress=False, **kw)
    return res, lines


def _outputs_ok(res):
    names = [p.name for p in res.outputs]
    assert names == ["results.jsonl", "dashboard.html", "brief.md"]
    assert all(p.is_file() for p in res.outputs)
    rows = [json.loads(x) for x in res.outputs[0].read_text(encoding="utf-8").splitlines()]
    run = rows[-1]
    assert run["type"] == "run" and run["command"] == "nightly" and run["run_id"] == res.run_id
    return run


# ---------------------------------------------------------------- Ablauf
def test_nightly_fake_chain_writes_reports_and_desk(monkeypatch, tmp_path):
    _fake_loader(monkeypatch)
    _fake_gates(monkeypatch)
    res, lines = _run(_cfg(tmp_path, symbols=("BTC", "ETH")))
    assert res.exit_code == 0 and not res.errors
    assert all(l.startswith("[20") and l.isascii() for l in lines)
    steps = [l.split("] ", 1)[1] for l in lines if "Schritt " in l]
    assert [s.split(":")[0] for s in steps] == ["Schritt %d/7" % i for i in range(1, 8)]
    run = _outputs_ok(res)
    assert run["ideas_source"] == "fallback" and len(run["ideas"]) == 2 and run["skipped_symbols"] == []
    desk = json.loads((tmp_path / "state" / "desk.json").read_text(encoding="utf-8"))
    assert desk["schema"] == 1 and len(desk["strategies"]) == 4  # 2 Ideen x 2 Symbole
    for sid, st in desk["strategies"].items():
        assert st["stage"] == "paper" and st["id"] == sid and "@" not in st["template"]
        assert sid == nightly.strategy_id(st["symbol"], st["template"], st["params"])
        assert st["history"][0]["from"] is None and st["idea"]["source"] == "fallback"
        assert st["wf"]["oos_days"] == 120.0 and st["gates"]["p2"] == 0.001 and st["gates"]["alpha4"] == 0.05
        assert st["spec_warnings"]  # perm2/perm4/train_days nicht SPEC
        assert st["idea"]["who_loses"] and st["idea"]["axes"]


def test_unknown_symbol_skipped_via_registry(monkeypatch, tmp_path):
    from strategy_desk import registry

    _fake_loader(monkeypatch)
    _fake_gates(monkeypatch)
    monkeypatch.setattr(registry, "refresh_registry", lambda cfg, session=None: {"entries": [{"hl": "BTC"}]})
    monkeypatch.setattr(registry, "exists", lambda sym, ex, cfg, reg=None: sym == "BTC")
    res, _ = _run(_cfg(tmp_path, symbols=("BTC", "NOPE"), source="binance_perp"))
    assert res.exit_code == 0
    assert [s["symbol"] for s in res.skipped_symbols] == ["NOPE"]
    assert {r.symbol for r in res.results} == {"BTC"}
    assert _outputs_ok(res)["skipped_symbols"][0]["symbol"] == "NOPE"


def test_no_registry_skips_all_but_writes_report(monkeypatch, tmp_path):
    from strategy_desk import registry

    def boom(cfg, session=None):
        raise DataError("HTTP 503 https://api.hyperliquid.xyz/info")
    monkeypatch.setattr(registry, "refresh_registry", boom)
    _fake_loader(monkeypatch)
    calls = []
    _fake_gates(monkeypatch, calls=calls)
    res, lines = _run(_cfg(tmp_path, symbols=("BTC", "ETH"), source="binance_perp"))
    assert calls == [] and res.results == []
    assert [s["symbol"] for s in res.skipped_symbols] == ["BTC", "ETH"]
    assert any("Registry-Pruefung nicht moeglich" in l for l in lines)
    assert res.exit_code == 1  # nichts pruefbar -> Fehler, aber Bericht + desk.json da
    _outputs_ok(res)
    assert nightly.load_desk(_cfg(tmp_path))["strategies"] == {}


def test_failing_symbol_does_not_stop_others(monkeypatch, tmp_path):
    _fake_loader(monkeypatch, fail=("BAD",))
    _fake_gates(monkeypatch)
    res, _ = _run(_cfg(tmp_path, symbols=("BTC", "BAD", "ETH")))
    assert res.exit_code == 1 and any("BAD" in e for e in res.errors)
    assert {r.symbol for r in res.results} == {"BTC", "ETH"}
    run = _outputs_ok(res)
    assert run["failed_symbols"] == ["BAD"]
    assert len(nightly.load_desk(_cfg(tmp_path))["strategies"]) == 4


def test_failing_idea_isolated(monkeypatch, tmp_path):
    from strategy_desk import ideas

    _fake_loader(monkeypatch)
    _fake_gates(monkeypatch)
    real = ideas.idea_template

    def tpl(idea):
        if idea.id == "f01":
            raise RuntimeError("kaputt")
        return real(idea)
    monkeypatch.setattr(ideas, "idea_template", tpl)
    res, _ = _run(_cfg(tmp_path), n_ideas=3)
    assert res.exit_code == 1 and any("f01" in e for e in res.errors)
    assert [r.template.split("@")[1] for r in res.results] == ["f02", "f03"]
    _outputs_ok(res)


def test_idea_symbols_intersection(monkeypatch, tmp_path):
    from strategy_desk import ideas

    _fake_loader(monkeypatch)
    calls = []
    _fake_gates(monkeypatch, calls=calls)
    real = ideas.generate_ideas

    def gen(n, cfg, session=None, log=None):
        s = real(n, cfg, session=session, log=log)
        s.ideas[0].symbols = ["eth", "DOGE"]
        return s
    monkeypatch.setattr(ideas, "generate_ideas", gen)
    res, lines = _run(_cfg(tmp_path, symbols=("BTC", "ETH")), n_ideas=1)
    assert calls == [("ETH", res.results[0].template)]
    assert any("DOGE" in l and "nicht im Lauf" in l for l in lines)


def test_nonspec_without_flag_not_in_desk(monkeypatch, tmp_path):
    _fake_loader(monkeypatch)
    _fake_gates(monkeypatch)
    res, lines = _run(_cfg(tmp_path), allow_nonspec=False)
    assert res.exit_code == 0 and len(res.survivors) == 2 and res.survivors_blocked == 2
    assert res.desk_changes == []
    assert nightly.load_desk(_cfg(tmp_path))["strategies"] == {}
    assert any("nicht SPEC-konform - nicht in desk.json uebernommen" in l for l in lines)
    assert "NICHT in desk.json" in nightly.format_summary(res)


def test_rerun_keeps_stage_and_retired(monkeypatch, tmp_path):
    _fake_loader(monkeypatch)
    _fake_gates(monkeypatch)
    cfg = _cfg(tmp_path)
    res1, _ = _run(cfg)
    desk = nightly.load_desk(cfg)
    ids = sorted(desk["strategies"])
    desk["strategies"][ids[0]]["stage"] = "small_live"
    desk["strategies"][ids[1]]["stage"] = "retired"
    nightly.save_desk(cfg, desk)
    res2, lines = _run(cfg)
    assert sorted(res2.desk_changes) == ids
    d2 = nightly.load_desk(cfg)["strategies"]
    assert d2[ids[0]]["stage"] == "small_live" and d2[ids[1]]["stage"] == "retired"
    assert d2[ids[0]]["run_id"] == res2.run_id and d2[ids[0]]["history"][-1]["to"] == "small_live"
    assert "erneut bestaetigt" in d2[ids[0]]["history"][-1]["reason"]
    assert len(d2[ids[1]]["history"]) == 1 and d2[ids[1]]["run_id"] == res1.run_id
    assert any("bleibt retired" in l for l in lines)


def test_rejected_ideas_not_in_desk(monkeypatch, tmp_path):
    _fake_loader(monkeypatch)
    _fake_gates(monkeypatch, passing=lambda tpl: tpl.name.endswith("f02"))
    res, _ = _run(_cfg(tmp_path))
    desk = nightly.load_desk(_cfg(tmp_path))["strategies"]
    assert len(desk) == 1 and list(desk.values())[0]["idea"]["id"] == "f02"


# ---------------------------------------------------------------- desk.json
def test_broken_desk_aborts_before_computing(monkeypatch, tmp_path, capsys):
    _fake_loader(monkeypatch)
    calls = []
    _fake_gates(monkeypatch, calls=calls)
    path = tmp_path / "state" / "desk.json"
    path.parent.mkdir(parents=True)
    path.write_text("{kaputt", encoding="utf-8")
    with pytest.raises(DataError, match="desk.json unlesbar"):
        _run(_cfg(tmp_path))
    rc = cli.main(["nightly", "--source", "synthetic", "--root", str(tmp_path), "--ideas", "1"])
    assert rc == 1 and "desk.json" in capsys.readouterr().err
    assert calls == [] and path.read_text(encoding="utf-8") == "{kaputt"
    for bad in ('[]', '{"schema": 2, "strategies": {}}', '{"schema": 1, "strategies": {"x": {}}}'):
        path.write_text(bad, encoding="utf-8")
        with pytest.raises(DataError):
            nightly.load_desk(_cfg(tmp_path))


def test_save_desk_atomic_on_failure(monkeypatch, tmp_path):
    cfg = _cfg(tmp_path)
    nightly.save_desk(cfg, {"schema": 1, "updated_utc": None, "strategies": {"a": {"stage": "paper"}}})
    before = nightly.desk_path(cfg).read_bytes()

    def bad_replace(a, b):
        raise OSError("Platte voll")
    monkeypatch.setattr(nightly.os, "replace", bad_replace)
    with pytest.raises(OSError):
        nightly.save_desk(cfg, {"schema": 1, "updated_utc": None, "strategies": {}})
    assert nightly.desk_path(cfg).read_bytes() == before
    assert sorted(p.name for p in nightly.desk_path(cfg).parent.iterdir()) == ["desk.json"]
    json.loads(before.decode("utf-8"))


def test_desk_write_error_counts_as_error_report_still_written(monkeypatch, tmp_path):
    _fake_loader(monkeypatch)
    _fake_gates(monkeypatch)

    def boom(cfg, desk):
        raise OSError("schreibgeschuetzt")
    monkeypatch.setattr(nightly, "save_desk", boom)
    res, _ = _run(_cfg(tmp_path))
    assert res.exit_code == 1 and any("desk.json" in e for e in res.errors)
    _outputs_ok(res)


def test_strategy_id_and_update_unit():
    assert nightly.strategy_id("BTC", "ema_cross@i03", {"mult": 1.5, "fast": 10.0}) == "BTC|ema_cross|fast=10,mult=1.5"
    r = research.ResearchResult(
        symbol="BTC", template="tsmom@x1", objective="pf", split=None,
        gates=[_gate(1), _gate(2), _gate(3, params={"n": 50}), _gate(4)], passed_all=True,
        verdict=research.VERDICT_PASSED, reason="", edge="e", who_loses="w", started_utc="", seconds=0.0,
        tf="4h", source="synthetic")
    desk = nightly.empty_desk()
    assert nightly.update_desk(desk, [r], "run1", None, False, ["nur 10 Permutationen"]) == []
    assert desk["strategies"] == {}
    ch = nightly.update_desk(desk, [r, r], "run1", None, False, [])
    assert ch == ["BTC|tsmom|n=50"] and desk["strategies"][ch[0]]["spec_warnings"] == []
    assert desk["strategies"][ch[0]]["idea"]["id"] == "x1"


# ---------------------------------------------------------------- CLI
def test_cli_show_ideas_computes_nothing(monkeypatch, tmp_path, capsys):
    def boom(*a, **k):
        raise AssertionError("darf nicht rechnen")
    monkeypatch.setattr(research, "run_research", boom)
    monkeypatch.setattr(data, "load_bars", boom)
    assert cli.main(["nightly", "--show-ideas", "--ideas", "3", "--root", str(tmp_path)]) == 0
    text = capsys.readouterr().out
    assert text.isascii() and "f01" in text and "nichts gerechnet" in text
    assert (tmp_path / "state" / "ideas_latest.json").is_file()
    assert not (tmp_path / "state" / "desk.json").exists() and not (tmp_path / "results").exists()


def test_cli_scheduler_and_help(tmp_path, capsys):
    assert cli.main(["nightly", "--scheduler", "--root", str(tmp_path)]) == 0
    text = capsys.readouterr().out
    assert text.isascii() and "schtasks" in text and "21" in text
    assert "nightly" not in cli.PLACEHOLDERS
    with pytest.raises(SystemExit):
        cli.build_parser().parse_args(["nightly", "-h"])
    h = capsys.readouterr().out
    for frag in ("--allow-nonspec", "--show-ideas", "--scheduler", "--ideas",
                 "nightly --symbols BTC ETH SOL --tf 4h", "--perm4 50 --ideas 3 --allow-nonspec"):
        assert frag in h
    assert h.isascii()
    assert cli.main(["nightly", "--ideas", "0", "--root", str(tmp_path)]) == 1


def test_cli_nightly_end_to_end_real_chain(tmp_path, capsys):
    """Echte Gates auf synthetic, eingebaute Ideen (kein Key), kleine Config."""
    rc = cli.main(["nightly", "--source", "synthetic", "--synthetic", "0.5", "--root", str(tmp_path),
                   "--train-days", "365", "--set", "gates.wf_min_days=30",
                   "--set", "data.synthetic_bars=%d" % ((365 + 120) * BPD),
                   "--perm2", "100", "--perm4", "20", "--ideas", "2", "--allow-nonspec", "--workers", "1"])
    cap = capsys.readouterr()
    assert rc == 0, cap.err
    assert cap.out.isascii() and "Zusammenfassung" in cap.out and "Exit-Code: 0" in cap.out
    desk = json.loads((tmp_path / "state" / "desk.json").read_text(encoding="utf-8"))
    assert desk["schema"] == 1 and isinstance(desk["strategies"], dict)
    for st in desk["strategies"].values():
        assert st["stage"] == "paper" and st["idea"]["source"] == "fallback"
    day = list((tmp_path / "results").iterdir())[0]
    assert {"results.jsonl", "dashboard.html", "brief.md"} <= {p.name for p in day.iterdir()}
    rows = [json.loads(x) for x in (day / "results.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [r["type"] for r in rows] == ["idea", "idea", "run"] and rows[-1]["command"] == "nightly"


# ---------------------------------------------------------------- research(templates=...)
def test_run_research_templates_param(monkeypatch, tmp_path):
    import dataclasses

    calls = []
    _fake_gates(monkeypatch, calls=calls)
    cfg = _cfg(tmp_path)
    cfg.research.templates = ["donchian"]
    tpl = dataclasses.replace(strategies.get("tsmom"), name="tsmom@t1")
    out = research.run_research("BTC", cfg, bars=_bars(), progress=False, templates=[tpl])
    assert [r.template for r in out] == ["tsmom@t1"] and out[0].passed_all
    old = research.run_research("BTC", cfg, bars=_bars(), progress=False)
    assert [r.template for r in old] == ["donchian"]
    assert [c[1] for c in calls] == ["tsmom@t1", "donchian"]
    with pytest.raises(ValueError):
        research.run_research("BTC", cfg, bars=_bars(), progress=False, templates=[])


def test_cli_scheduler_uses_package_dir_not_root(tmp_path, capsys):
    from strategy_desk.config import project_root

    assert cli.main(["nightly", "--scheduler", "--root", str(tmp_path)]) == 0
    text = capsys.readouterr().out
    assert str(project_root()) in text and str(tmp_path) not in text
