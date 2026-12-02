"""Phase 5: research schreibt results.jsonl + dashboard.html + brief.md; --rebuild ohne Rechnen."""
from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from strategy_desk import brief, cli, report
from tests.test_cli import _E2E, _ascii, _fake_gates, _install_fake, _real_chain, _small_research_args

RUN_FIELDS = ("type", "schema", "run_id", "started_utc", "n_ideas", "n_ideas_oos", "settings")
IDEA_FIELDS = ("type", "run_id", "symbol", "template", "verdict", "reason", "gates")


def _day_dir(root: Path) -> Path:
    dirs = sorted((root / "results").iterdir())
    assert len(dirs) == 1 and re.fullmatch(r"\d{4}-\d{2}-\d{2}", dirs[0].name), dirs
    return dirs[0]


def _lines(jsonl: Path):
    recs = [json.loads(line) for line in jsonl.read_text(encoding="utf-8").splitlines() if line.strip()]
    for r in recs:
        for f in (RUN_FIELDS if r["type"] == "run" else IDEA_FIELDS):
            assert f in r, (r["type"], f)
    return recs


def _decision(text: str) -> str:
    lines = text.split("\n")
    assert lines.count(brief.DECISION_HEADING) == 1
    body = [x for x in lines[lines.index(brief.DECISION_HEADING) + 1:] if x.strip()]
    assert len(body) == 1 and body[0].startswith("- "), body
    return body[0][2:]


def _check_outputs(day: Path):
    for name in cli.OUTPUT_FILES:
        assert (day / name).is_file(), name
    html = (day / "dashboard.html").read_bytes().decode("utf-8")
    assert "<script" not in html.lower()
    text = (day / "brief.md").read_bytes().decode("utf-8")
    return _lines(day / "results.jsonl"), html, text, _decision(text)


def _snapshot(day: Path):
    return {n: (day / n).read_bytes() for n in ("dashboard.html", "brief.md")}


def _forbid_compute(monkeypatch):
    """--rebuild darf weder Daten laden noch rechnen noch ins Netz."""
    import strategy_desk.data as data
    import strategy_desk.net as net
    import strategy_desk.research as research

    def boom(*a, **k):
        raise AssertionError("--rebuild darf nichts laden/rechnen")

    monkeypatch.setattr(data, "load_bars", boom)
    monkeypatch.setattr(research, "run_research", boom)
    for name in ("get_json", "post_json", "request_json", "http_get", "http_post"):
        if hasattr(net, name):
            monkeypatch.setattr(net, name, boom)
    import requests

    monkeypatch.setattr(requests.Session, "request", boom)


@pytest.mark.skipif(not _real_chain(), reason="gates.run_gates/walkforward fehlen")
def test_synthetic_end_to_end_append_and_rebuild(tmp_path, capsys, monkeypatch):
    args = _small_research_args(tmp_path, *_E2E)  # kleine Config, tsmom besteht alle 4 Gates
    assert cli.main(args) == 0
    cap = capsys.readouterr()
    _ascii(cap.out + cap.err)
    day = _day_dir(tmp_path)
    recs, html, text, dec = _check_outputs(day)
    assert [r["type"] for r in recs] == ["idea", "run"]
    run1 = recs[-1]["run_id"]
    assert recs[0]["run_id"] == run1 and recs[0]["passed_all"] is True
    assert recs[-1]["n_ideas"] == 1 and recs[-1]["n_ideas_oos"] == 1
    assert run1 in text and run1 in html
    # kleine Config ist nicht SPEC-konform -> genau diese Entscheidung
    assert dec.startswith("Lauf war nicht SPEC-konform (")
    for name in cli.OUTPUT_FILES:
        assert str(day / name) in cap.out
    assert "Ergebnisse (Lauf %s):" % run1 in cap.out
    first = _snapshot(day)

    # zweiter Lauf am selben Tag haengt an; Dashboard/Brief zeigen den letzten Lauf
    assert cli.main(args) == 0
    capsys.readouterr()
    recs2 = _lines(day / "results.jsonl")
    assert recs2[:2] == recs  # alte Zeilen unveraendert
    runs = [r for r in recs2 if r["type"] == "run"]
    assert len(runs) == 2 and runs[1]["run_id"] != run1
    run2 = runs[1]["run_id"]
    assert run2 in (day / "brief.md").read_text(encoding="utf-8")
    second = _snapshot(day)

    # --rebuild: byte-identisch, ohne Rechnen/Laden
    _forbid_compute(monkeypatch)
    for name in second:
        (day / name).unlink()
    assert cli.main(["research", "--rebuild", str(day / "results.jsonl")]) == 0
    out = capsys.readouterr().out
    _ascii(out)
    assert "nichts gerechnet" in out and str(day / "brief.md") in out
    assert _snapshot(day) == second
    # Ordner als PFAD + frueherer Lauf per --run-id
    assert cli.main(["research", "--rebuild", str(day), "--run-id", run1]) == 0
    assert _snapshot(day) == first
    assert "Ergebnisse (Lauf %s):" % run1 in capsys.readouterr().out
    assert cli.main(["research", "--rebuild", str(day)]) == 0
    assert _snapshot(day) == second
    assert len(_lines(day / "results.jsonl")) == 4  # --rebuild haengt nichts an


def test_fake_gates_survivor_and_rejections(monkeypatch, tmp_path, capsys):
    _install_fake(monkeypatch, "gates", _fake_gates())
    code = cli.main(_small_research_args(tmp_path, "--strategy", "donchian,tsmom,ema_cross",
                                         "--perm2", "1000", "--perm4", "200"))
    assert code == 0, capsys.readouterr().err
    day = _day_dir(tmp_path)
    recs, html, text, dec = _check_outputs(day)
    assert [r.get("template") for r in recs] == ["donchian", "tsmom", "ema_cross", None]
    assert "## Ueberlebende (1)" in text and "## Abgelehnt (2)" in text
    assert "- BTC | donchian | Gate 1 | PF 1.02 < 1.15" in text
    assert "- BTC | ema_cross | Gate 3 | WF-PF 1.04 < 1.10" in text
    assert "Gate 2 p = 0.0099 (alpha 0.01); Gate 4 p = 0.0196 (alpha 0.05)" in text
    # nur train_days weicht von der SPEC ab -> trotzdem Wiederholungs-Entscheidung
    assert dec.startswith("Lauf war nicht SPEC-konform (train_days 365 statt 1460")


def test_zero_survivors_insufficient_data_all_files(tmp_path, capsys):
    code = cli.main(["research", "--source", "synthetic", "--synthetic", "0.5", "--set", "data.synthetic_bars=3000",
                     "--strategy", "tsmom,donchian", "--root", str(tmp_path)])
    assert code == 0
    day = _day_dir(tmp_path)
    recs, html, text, dec = _check_outputs(day)
    assert [r["verdict"] for r in recs[:-1]] == ["insufficient_data"] * 2
    assert dec.startswith("Daten/Fehler pruefen: 2 Idee(n) mit insufficient_data (tsmom auf BTC, donchian auf BTC)")
    assert "## Ueberlebende (0)" in text


def test_zero_survivors_rejected_nothing_to_do(monkeypatch, tmp_path, capsys):
    fake = _fake_gates()  # alles ausser tsmom/ema_cross scheitert an Gate 1
    _install_fake(monkeypatch, "gates", fake)
    assert cli.main(_small_research_args(tmp_path, "--strategy", "donchian,rsi_revert")) == 0
    day = _day_dir(tmp_path)
    recs, html, text, dec = _check_outputs(day)
    assert dec == "Nichts zu tun - keine Idee hat alle 4 Gates bestanden. Neue Ideen testen oder abwarten."
    assert "## Abgelehnt (2)" in text


def test_write_error_exit_1(tmp_path, capsys, monkeypatch):
    def full(path, records):
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(report, "append_jsonl", full)
    code = cli.main(["research", "--source", "synthetic", "--synthetic", "0.5", "--set", "data.synthetic_bars=3000",
                     "--strategy", "tsmom", "--root", str(tmp_path)])
    cap = capsys.readouterr()
    assert code == 1
    _ascii(cap.out + cap.err)
    assert "FEHLER: results.jsonl konnte nicht geschrieben werden" in cap.err
    assert "No space left on device" in cap.err and "Traceback" not in cap.err
    assert not any((tmp_path / "results").rglob("*.html"))


def test_view_error_keeps_jsonl_exit_1(tmp_path, capsys, monkeypatch):
    import strategy_desk.brief as brief_mod

    def fail(path, run, ideas):
        raise PermissionError("schreibgeschuetzt")

    monkeypatch.setattr(brief_mod, "write_brief", fail)
    code = cli.main(["research", "--source", "synthetic", "--synthetic", "0.5", "--set", "data.synthetic_bars=3000",
                     "--strategy", "tsmom", "--root", str(tmp_path)])
    cap = capsys.readouterr()
    assert code == 1
    assert "FEHLER: dashboard.html/brief.md konnten nicht geschrieben werden" in cap.err
    assert "research --rebuild" in cap.err
    assert (_day_dir(tmp_path) / "results.jsonl").is_file()


# ------------------------------------------------------------ --rebuild aus handgeschriebener Datei

def _write_fixture(path: Path) -> list:
    rid1, rid2 = "20261202T010000Z-aaaaaa", "20261202T020000Z-bbbbbb"
    recs = []
    for rid, verdict in ((rid1, "abgelehnt in Gate 1"), (rid2, "insufficient_data")):
        gates = [{"gate": 1, "name": "In-sample", "passed": False, "reason": "PF 0.9 < 1.15", "metrics": {}}] \
            if verdict.startswith("abgelehnt") else []
        recs.append({"type": "idea", "run_id": rid, "symbol": "BTC", "template": "tsmom", "verdict": verdict,
                     "reason": "zu wenig" if not gates else "PF 0.9 < 1.15", "passed_all": False, "gates": gates})
        recs.append({"type": "run", "schema": 1, "run_id": rid, "started_utc": rid[:4] + "-12-02T00:00:00Z",
                     "finished_utc": None, "symbols": ["BTC"], "templates": ["tsmom"], "settings": {},
                     "spec_warnings": [], "n_ideas": 1, "n_ideas_oos": 0, "multiple_testing": {}})
    report.append_jsonl(path, recs)
    return [rid1, rid2]


def test_rebuild_from_fixture_no_compute(tmp_path, capsys, monkeypatch):
    _forbid_compute(monkeypatch)
    jsonl = tmp_path / "2026-12-02" / "results.jsonl"
    rid1, rid2 = _write_fixture(jsonl)
    before = jsonl.read_bytes()
    assert cli.main(["research", "--rebuild", str(jsonl)]) == 0
    text = (jsonl.parent / "brief.md").read_text(encoding="utf-8")
    assert rid2 in text and _decision(text).startswith("Daten/Fehler pruefen")
    assert "<script" not in (jsonl.parent / "dashboard.html").read_text(encoding="utf-8").lower()
    assert cli.main(["research", "--rebuild", str(jsonl.parent), "--run-id", rid1]) == 0
    text = (jsonl.parent / "brief.md").read_text(encoding="utf-8")
    assert rid1 in text and _decision(text).startswith("Nichts zu tun")
    assert jsonl.read_bytes() == before
    assert not (tmp_path / "state").exists() and not (tmp_path / "data").exists()


def test_rebuild_errors_exit_1(tmp_path, capsys):
    assert cli.main(["research", "--rebuild", str(tmp_path / "fehlt.jsonl")]) == 1
    assert "results.jsonl nicht gefunden" in capsys.readouterr().err
    assert cli.main(["research", "--rebuild", str(tmp_path)]) == 1  # Ordner ohne results.jsonl
    capsys.readouterr()
    bad = tmp_path / "results.jsonl"
    bad.write_text('{"type": "run"\n', encoding="utf-8")
    assert cli.main(["research", "--rebuild", str(bad)]) == 1
    e = capsys.readouterr().err
    assert "Zeile 1" in e and "Traceback" not in e
    _write_fixture(tmp_path / "ok" / "results.jsonl")
    assert cli.main(["research", "--rebuild", str(tmp_path / "ok"), "--run-id", "nope"]) == 1
    assert "nicht gefunden" in capsys.readouterr().err
    assert not (tmp_path / "ok" / "brief.md").exists()


def test_run_id_without_rebuild_exit_1(tmp_path, capsys):
    assert cli.main(["research", "--run-id", "x", "--root", str(tmp_path)]) == 1
    assert "--run-id nur zusammen mit --rebuild" in capsys.readouterr().err
    assert not (tmp_path / "results").exists()


def test_help_mentions_rebuild(capsys):
    assert cli.main(["research", "-h"]) == 0
    text = capsys.readouterr().out
    _ascii(text)
    assert "python -m strategy_desk research --rebuild results/2026-12-02/results.jsonl" in text
    assert "--run-id ID" in text and "dashboard.html" in text and "brief.md" in text


def test_failed_symbol_appears_in_log_and_brief(monkeypatch, tmp_path):
    """Symbol, das nicht geladen werden kann, steht als failed_symbols im Log und im Brief."""
    from strategy_desk import cli, report, research
    from strategy_desk.net import DataError

    real = research.run_research

    def flaky(sym, cfg, *a, **k):
        if sym == "NOPE":
            raise DataError("NOPE: keine Daten")
        return real(sym, cfg, *a, **k)

    monkeypatch.setattr(research, "run_research", flaky)
    args = _small_research_args(tmp_path, "--symbols", "BTC", "NOPE", "--strategy", "tsmom")
    assert cli.main(args) == 1
    files = sorted((tmp_path / "results").glob("*/results.jsonl"))
    runs, ideas = report.load_jsonl(files[-1])
    assert runs[-1]["failed_symbols"] == ["NOPE"]
    brief = (files[-1].parent / "brief.md").read_text(encoding="utf-8")
    assert "NOPE" in brief
