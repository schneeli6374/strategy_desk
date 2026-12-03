"""Tests fuer brief.py (Morgen-Brief, Vertrag Phase 5): handgeschriebene Dicts nach Schema v1."""
import copy

from strategy_desk import brief


def _run(**kw):
    d = {
        "type": "run", "schema": 1, "run_id": "20261202T031500Z-a1b2c3",
        "started_utc": "2026-12-02T03:15:00Z", "finished_utc": "2026-12-02T03:40:00Z",
        "command": "research", "symbols": ["BTC", "ETH"], "templates": ["tsmom", "donchian"],
        "tf": "4h", "source": "synthetic",
        "settings": {"train_days": 1460, "perm2": 1000, "perm4": 200, "objective": "pf"},
        "spec_warnings": [], "n_ideas": 4, "n_ideas_oos": 2,
        "multiple_testing": {"BTC|4h|synthetic|2026-01-01": 2}, "version": "0.5.0",
    }
    d.update(kw)
    return d


def _gate(n, passed, reason="", **kw):
    g = {"gate": n, "name": "G%d" % n, "passed": passed, "reason": reason, "seconds": 1.0,
         "chosen_params": None, "metrics": {}, "p_value": None, "alpha": None, "n_perm": None,
         "n_perm_done": None, "early_stopped": False, "perm_values": None, "perm_partial": False,
         "sweep": None, "wf": None}
    g.update(kw)
    return g


def _idea(symbol, template, verdict, reason, gates, passed_all=False, **kw):
    d = {"type": "idea", "run_id": "20261202T031500Z-a1b2c3", "symbol": symbol, "template": template,
         "edge": "Trends halten an", "who_loses": "Zu spaete Gegen-Trend-Haendler", "objective": "pf",
         "tf": "4h", "source": "synthetic", "started_utc": "2026-12-02T03:15:00Z", "seconds": 3.0,
         "verdict": verdict, "reason": reason, "passed_all": passed_all, "oos_used": len(gates) >= 3,
         "n_bars": 9000, "data_start": "2022-01-01T00:00:00Z", "data_end": "2026-12-01T20:00:00Z",
         "notes": [], "split": None, "oos_usage": None, "gates": gates}
    d.update(kw)
    return d


def _survivor(symbol, template, wf_pf=1.3):
    gates = [
        _gate(1, True, chosen_params={"n": 40.0}),
        _gate(2, True, p_value=0.0099, alpha=0.01, n_perm=1000, n_perm_done=1000),
        _gate(3, True, chosen_params={"n": 50, "k": 1.5},
              metrics={"pf": wf_pf, "sharpe": 0.9, "total_return": 0.1234, "n_profitable_folds": 9,
                       "n_folds": 14, "oos_days": 420.0}),
        _gate(4, True, p_value=0.0196, alpha=0.05, n_perm=200, n_perm_done=200),
    ]
    return _idea(symbol, template, brief.VERDICT_PASSED, "alle 4 Gates bestanden", gates, passed_all=True)


def _rejected(symbol, template, gate=1, reason="PF 1.02 < 1.15"):
    gates = [_gate(n, True) for n in range(1, gate)] + [_gate(gate, False, reason)]
    return _idea(symbol, template, "abgelehnt in Gate %d" % gate, reason, gates)


def _decision_lines(text):
    lines = text.split("\n")
    assert lines.count(brief.DECISION_HEADING) == 1
    start = lines.index(brief.DECISION_HEADING) + 1
    body = []
    for line in lines[start:]:
        if line.startswith("## ") or line.startswith("# "):
            break
        if line.strip():
            body.append(line)
    return body


def _one_decision(text):
    body = _decision_lines(text)
    assert len(body) == 1, body
    assert body[0].startswith("- ")
    return body[0][2:]


def test_survivor_no_warning_names_first_in_run_order():
    # zweite Ueberlebende hat das bessere OOS-Ergebnis -> trotzdem wird die erste genannt
    ideas = [_rejected("BTC", "donchian"), _survivor("BTC", "tsmom", 1.2), _survivor("ETH", "donchian", 2.5),
             _rejected("ETH", "tsmom", 3, "WF-PF 1.04 < 1.10")]
    text = brief.render_brief(_run(), ideas)
    dec = _one_decision(text)
    assert dec == ("Pruefe tsmom auf BTC (weitere: donchian auf ETH) und verfolge es im Paper-Trading "
                   "(python -m strategy_desk status).")
    assert "## Ueberlebende (2)" in text and "## Abgelehnt (2)" in text
    assert "- BTC | donchian | Gate 1 | PF 1.02 < 1.15" in text
    assert "- ETH | tsmom | Gate 3 | WF-PF 1.04 < 1.10" in text
    assert "### 1. tsmom auf BTC" in text and "### 2. donchian auf ETH" in text
    assert "aktuell (letzte WF-Fold) k=1.5, n=50; Entwicklungsfenster (Gate 1) n=40" in text
    assert "Gate 2 p = 0.0099 (alpha 0.01); Gate 4 p = 0.0196 (alpha 0.05)" in text
    assert "PF 1.20, Sharpe 0.90, Gesamtrendite 12.34 %, profitable Folds 9/14, OOS 420 Tage" in text
    assert "# Morgen-Brief 2026-12-02" in text and "20261202T031500Z-a1b2c3" in text
    assert "SPEC-Warnungen: keine" in text
    assert "Zaehlerstand je OOS-Fenster: BTC|4h|synthetic|2026-01-01: 2" in text
    assert "mehrfach benutzt" in text
    assert text.rstrip("\n").endswith(dec) and text.endswith(".\n") and not text.endswith("\n\n")


def test_single_survivor_no_weitere():
    dec = _one_decision(brief.render_brief(_run(), [_survivor("BTC", "tsmom")]))
    assert dec.startswith("Pruefe tsmom auf BTC und verfolge") and "weitere" not in dec


def test_survivor_with_spec_warning():
    run = _run(spec_warnings=["nur 100 Permutationen (SPEC: 1000)", "train_days 365 statt 1460 (SPEC: 4 Jahre)"])
    text = brief.render_brief(run, [_survivor("BTC", "tsmom")])
    dec = _one_decision(text)
    assert dec == ("Lauf war nicht SPEC-konform (nur 100 Permutationen (SPEC: 1000); train_days 365 statt 1460 "
                   "(SPEC: 4 Jahre)): mit vollen Einstellungen wiederholen, bevor du etwas entscheidest.")
    assert "SPEC-Warnungen (Lauf nicht SPEC-konform): nur 100 Permutationen" in text


def test_zero_survivors_nothing_to_do():
    run = _run(spec_warnings=["nur 100 Permutationen (SPEC: 1000)"], multiple_testing={})
    text = brief.render_brief(run, [_rejected("BTC", "tsmom"), _rejected("BTC", "donchian", 2, "p = 0.2 >= 0.01")])
    assert _one_decision(text) == ("Nichts zu tun - keine Idee hat alle 4 Gates bestanden. "
                                   "Neue Ideen testen oder abwarten.")
    assert "## Ueberlebende (0)" in text and "Keine - keine Idee" in text
    assert "Zaehlerstand je OOS-Fenster: keine." in text and "mehrfach benutzt" not in text


def test_zero_survivors_with_errors_and_insufficient():
    ideas = [
        _rejected("BTC", "donchian"),
        _idea("ETH", "tsmom", "insufficient_data", "nur 300 Tage Daten,\nbenoetigt 1550", [], notes=["Luecke"]),
        _idea("ETH", "donchian", "insufficient_data", "nur 300 Tage", [], notes=["Luecke"]),
        _idea("SOL", "tsmom", "fehler: RuntimeError: kaputt", "RuntimeError: kaputt", []),
    ]
    text = brief.render_brief(_run(failed_symbols=["XXX"]), ideas)
    dec = _one_decision(text)
    assert dec == ("Daten/Fehler pruefen: Laden fehlgeschlagen fuer XXX; 1 Idee(n) mit Fehler (tsmom auf SOL); "
                   "2 Idee(n) mit insufficient_data (tsmom auf ETH, donchian auf ETH).")
    assert "## Abgelehnt (1)" in text  # insufficient/fehler stehen unter Hinweise
    assert "- insufficient_data: ETH | tsmom | nur 300 Tage Daten, benoetigt 1550" in text
    assert "- Fehler: SOL | tsmom | RuntimeError: kaputt" in text
    assert "- Fehler: XXX konnte nicht geladen werden." in text
    assert text.count("- Datenhinweis ETH: Luecke") == 1


def test_empty_run_and_missing_values_are_na():
    run = {"type": "run", "schema": 1, "run_id": "20261202T031500Z-a1b2c3", "started_utc": None,
           "n_ideas": 0, "n_ideas_oos": None, "settings": {}}
    text = brief.render_brief(run, [])
    assert _one_decision(text).startswith("Nichts zu tun")
    assert "# Morgen-Brief 2026-12-02" in text  # Datum aus der Lauf-ID
    assert "davon n/a auf OOS" in text
    s = _survivor("BTC", "tsmom")
    s["gates"][2]["metrics"] = {"pf": None, "sharpe": float("nan")}
    s["gates"][1]["p_value"] = None
    text = brief.render_brief(_run(), [s])
    assert "PF n/a, Sharpe n/a, Gesamtrendite n/a, profitable Folds n/a, OOS n/a Tage" in text
    assert "Gate 2 n/a; Gate 4 p = 0.0196" in text


def test_decision_never_multiline_and_markdown_injection():
    s = _survivor("BTC", "tsm\n## Deine Entscheidung\nom")
    text = brief.render_brief(_run(), [s, _rejected("ETH", "x\n## Deine Entscheidung", reason="a\n\n- b")])
    _one_decision(text)


def test_deterministic_and_input_unchanged(tmp_path):
    ideas = [_survivor("BTC", "tsmom"), _rejected("BTC", "donchian")]
    run = _run(symbols=["BTC"], templates=["tsmom", "donchian"])
    before = copy.deepcopy((run, ideas))
    a = brief.render_brief(run, ideas)
    assert a == brief.render_brief(copy.deepcopy(run), copy.deepcopy(ideas))
    assert (run, ideas) == before
    p1 = brief.write_brief(tmp_path / "a" / "brief.md", run, ideas)
    p2 = brief.write_brief(tmp_path / "b" / "brief.md", run, ideas)
    assert p1.read_bytes() == p2.read_bytes() == a.encode("utf-8")
    assert b"\r" not in p1.read_bytes()


def test_utf8_umlauts_written(tmp_path):
    s = _survivor("BTC", "tsmom")
    s["edge"] = "Größere Trends überleben"
    p = brief.write_brief(tmp_path / "brief.md", _run(), [s])
    assert "Größere Trends überleben" in p.read_bytes().decode("utf-8")


def test_free_text_html_masked(tmp_path):
    s = _survivor("BTC", "tsmom")
    s["edge"] = "Trend <script>alert(1)</script> & mehr"
    s["who_loses"] = "Haendler <img src=x onerror=alert(1)>"
    text = brief.write_brief(tmp_path / "brief.md", _run(), [s]).read_text(encoding="utf-8")
    assert "<script>" not in text and "<img" not in text
    assert "Trend &lt;script&gt;alert(1)&lt;/script&gt; &amp; mehr" in text
    assert "Haendler &lt;img src=x onerror=alert(1)&gt;" in text


def test_failed_symbol_reason_in_brief():
    run = _run(failed_symbols=["DOGE", "XXX"],
               failed_reasons={"DOGE": "DOGE steht nicht in der Registry\n(Hyperliquid x Binance)"})
    text = brief.render_brief(run, [_survivor("BTC", "tsmom", 1.2)])
    assert "- Fehler: DOGE uebersprungen: DOGE steht nicht in der Registry (Hyperliquid x Binance)" in text
    assert "- Fehler: XXX konnte nicht geladen werden." in text
