"""Tests fuer strategy_desk.dashboard (nur handgeschriebene Dicts nach Schema v1)."""

import copy
import math
import re
from html.parser import HTMLParser

import pytest

from strategy_desk import dashboard
from strategy_desk.dashboard import render_dashboard, write_dashboard

VOID = {"area", "base", "br", "col", "embed", "hr", "img", "input", "link", "meta", "source", "track", "wbr"}


class _Strict(HTMLParser):
    """Stapel-Pruefung: jedes nicht-leere Element wird in passender Reihenfolge geschlossen."""

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.stack = []
        self.errors = []
        self.counts = {}
        self.attrs = []
        self.text = []

    def handle_starttag(self, tag, attrs):
        self.attrs.append((tag, dict(attrs)))
        self.counts[tag] = self.counts.get(tag, 0) + 1
        if tag not in VOID:
            self.stack.append(tag)

    def handle_startendtag(self, tag, attrs):
        self.attrs.append((tag, dict(attrs)))
        self.counts[tag] = self.counts.get(tag, 0) + 1

    def handle_endtag(self, tag):
        if tag in VOID:
            return
        if not self.stack or self.stack[-1] != tag:
            self.errors.append("unerwartet </%s>, offen: %r" % (tag, self.stack[-3:]))
            return
        self.stack.pop()

    def handle_data(self, data):
        self.text.append(data)


def parse(doc):
    p = _Strict()
    p.feed(doc)
    p.close()
    assert p.errors == []
    assert p.stack == []
    return p


# ---------------------------------------------------------------------------
# Fixtures (Schema v1)
# ---------------------------------------------------------------------------

RUN_ID = "20261202T031500Z-a1b2c3"


def make_run(n_ideas=2, n_oos=1, warnings=None):
    return {
        "type": "run", "schema": 1, "run_id": RUN_ID,
        "started_utc": "2026-12-02T03:15:00+00:00", "finished_utc": "2026-12-02T03:40:12+00:00",
        "command": "research", "symbols": ["BTC"], "templates": ["donchian_breakout", "rsi_revert"],
        "tf": "1h", "source": "synthetic",
        "settings": {"train_days": 365, "perm2": 1000, "perm4": 200, "workers": 4, "objective": "sharpe",
                     "gates": {"alpha2": 0.01, "alpha4": 0.05}, "sweep": {"smooth": 1}},
        "spec_warnings": list(warnings or []), "n_ideas": n_ideas, "n_ideas_oos": n_oos,
        "multiple_testing": {"BTC|1h|2025-01-01..2026-11-30": 3}, "version": "0.1.0",
    }


def make_sweep():
    # 2D: lookback (3) x mult (4); Schluessel absichtlich alphabetisch sortiert wie bei sort_keys
    grid = [0.1, 0.4, 0.5, 0.2,
            0.3, 0.8, 0.9, 1.6,
            0.2, 0.6, 0.7, 0.1]
    return {
        "axes": {"lookback": [10, 20, 30], "mult": [1.0, 1.5, 2.0, 2.5]},
        "shape": [3, 4], "metric_grid": grid, "pf_grid": [1.0 + g for g in grid],
        "smoothed": [g * 0.9 for g in grid], "chosen_idx": 6, "chosen_params": {"lookback": 20, "mult": 2.0},
        "peak_idx": 7, "value_at": 0.9, "smoothed_at": 0.81, "peak": 1.6, "ratio": 0.56, "frac_pf_gt_1": 1.0,
        "plateau_ok": True, "reasons": [], "at_border": False, "base": 0.0, "objective": "sharpe",
    }


def make_wf(n_folds=3):
    folds = []
    for k in range(n_folds):
        folds.append({
            "k": k, "train_start_time": "2025-%02d-01T00:00:00+00:00" % (1 + k % 12),
            "train_end_time": "2025-%02d-28T23:00:00+00:00" % (1 + k % 12),
            "oos_start_time": "2026-%02d-01T00:00:00+00:00" % (1 + k % 12),
            "oos_end_time": "2026-%02d-28T23:00:00+00:00" % (1 + k % 12),
            "n_oos": 672, "params": {"lookback": 20, "mult": 2.0}, "oos_return": 0.01 * (k - 1),
            "oos_pf": 1.1, "oos_sharpe": 0.7, "n_trades": 5, "profitable": k != 0, "plateau_ok": True,
        })
    times = ["2026-%02d-%02dT00:00:00+00:00" % (1 + i // 28, 1 + i % 28) for i in range(84)]
    values = [math.exp(0.001 * i * (1 if i % 7 else -2)) for i in range(84)]
    return {"D": 9000, "dropped_last": False, "oos_days": 84.0, "value": 0.75,
            "stats": {"pf": 1.3, "sharpe": 0.75, "total_return": 0.06, "max_drawdown": 0.04, "n_trades": 15},
            "folds": folds, "equity": {"times": times, "values": values}}


def make_gate(n, passed=True, **kw):
    g = {"gate": n, "name": dashboard.GATE_DEFAULT_NAMES[n], "passed": passed, "reason": kw.pop("reason", ""),
         "seconds": 1.5, "chosen_params": None, "metrics": {}, "p_value": None, "alpha": None,
         "n_perm": None, "n_perm_done": None, "early_stopped": False, "perm_values": None,
         "perm_partial": False, "sweep": None, "wf": None}
    if n == 1:
        g.update(chosen_params={"lookback": 20, "mult": 2.0}, sweep=make_sweep(),
                 metrics={"pf": 1.4, "sharpe": 0.9, "n_trades": 40, "total_return": 0.25, "max_drawdown": 0.1,
                          "value_at": 0.9, "objective": "sharpe", "plateau_ratio": 0.56, "frac_pf_gt_1": 1.0})
    elif n in (2, 4):
        perm = [((i * 37) % 101) / 100.0 - 0.3 for i in range(200)]
        g.update(p_value=0.004975, alpha=0.01 if n == 2 else 0.05, n_perm=200, n_perm_done=200,
                 perm_values=perm, metrics={"real": 0.93, "perm_mean": 0.2, "perm_std": 0.29, "perm_max": 0.7,
                                            "hits": 0, "objective": "sharpe"})
    elif n == 3:
        g.update(wf=make_wf(), chosen_params={"lookback": 20, "mult": 2.0},
                 metrics={"pf": 1.3, "sharpe": 0.75, "total_return": 0.06, "n_folds": 3,
                          "profitable_folds_frac": 0.667, "value": 0.75, "objective": "sharpe"})
    g.update(kw)
    return g


SPLIT = {"n_total": 20000, "dev_end": 9000, "dev_start_time": "2024-01-01T00:00:00+00:00",
         "dev_end_time": "2025-01-10T23:00:00+00:00", "wf_start_time": "2025-01-11T00:00:00+00:00",
         "wf_end_time": "2026-11-30T23:00:00+00:00", "dev_days": 376.0, "wf_days": 690.0,
         "n_dev": 9000, "n_wf": 11000, "train_days": 365.0, "wf_min_days": 180.0}


def make_idea(template="donchian_breakout", gates=None, verdict="bestanden (alle 4 Gates)",
              reason="alle 4 Gates bestanden", passed_all=True, split=SPLIT):
    return {
        "type": "idea", "run_id": RUN_ID, "symbol": "BTC", "template": template,
        "edge": "Ausbrueche halten an, weil Stopps nachziehen.", "who_loses": "Spaete Gegentrend-Haendler.",
        "objective": "sharpe", "tf": "1h", "source": "synthetic", "started_utc": "2026-12-02T03:15:01+00:00",
        "seconds": 120.5, "verdict": verdict, "reason": reason, "passed_all": passed_all, "oos_used": True,
        "n_bars": 20000, "data_start": "2024-01-01T00:00:00+00:00", "data_end": "2026-11-30T23:00:00+00:00",
        "notes": [], "split": copy.deepcopy(split) if split else None,
        "oos_usage": {"count": 3, "overlap_count": 1},
        "gates": [make_gate(n) for n in range(1, 5)] if gates is None else gates,
    }


def idea_rejected_g2():
    gates = [make_gate(1), make_gate(2, passed=False, p_value=0.3, early_stopped=True, perm_partial=True,
                                       n_perm_done=60, perm_values=[0.1 * (i % 9) for i in range(60)],
                                       reason="p = 0.3000 >= alpha 0.01")]
    return make_idea("rsi_revert", gates=gates, verdict="abgelehnt in Gate 2",
                     reason="p = 0.3000 >= alpha 0.01", passed_all=False)


def idea_insufficient():
    return make_idea("rsi_revert", gates=[], verdict="insufficient_data", reason="nur 300 Bars",
                     passed_all=False, split=None)


def idea_error():
    d = make_idea("broken", gates=[], verdict="fehler: keine Gate-Ergebnisse",
                  reason="keine Gate-Ergebnisse", passed_all=False, split=None)
    d["oos_usage"] = None
    return d


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

def full_doc():
    return render_dashboard(make_run(4, 1), [make_idea(), idea_rejected_g2(), idea_insufficient(), idea_error()])


def test_no_script_no_external_resources_and_meta():
    doc = full_doc()
    assert "<script" not in doc.lower()
    assert "<meta charset=\"utf-8\">" in doc
    assert 'name="viewport"' in doc
    assert "prefers-color-scheme: dark" in doc.replace("prefers-color-scheme:dark", "prefers-color-scheme: dark")
    p = parse(doc)
    for tag, attrs in p.attrs:
        for key in ("src", "href", "xlink:href", "action"):
            v = attrs.get(key)
            if v is not None:
                assert v.startswith("#"), (tag, key, v)
    assert "url(" not in doc and "@import" not in doc
    for tag in ("img", "link", "iframe", "object", "embed"):
        assert tag not in p.counts
    doc.encode("utf-8")


def test_structure_balanced():
    p = parse(full_doc())
    assert p.counts["section"] >= 5  # Uebersicht + 4 Ideen
    assert p.counts["svg"] >= 3


def test_all_gates_visible_per_idea():
    doc = full_doc()
    sections = re.findall(r'<section class="idea".*?</section>', doc, flags=re.S)
    assert len(sections) == 4
    for sec in sections:
        for n in range(1, 5):
            assert "Gate %d –" % n in sec
    # abgelehnt in Gate 2: Gate 3/4 grau und "nicht erreicht"
    rej = sections[1]
    assert rej.count("nicht erreicht") == 2
    assert "durchgefallen" in rej and "bestanden" in rej
    assert "Teilverteilung (früh abgebrochen)" in rej
    assert sections[0].count("bestanden</span>") == 4


def test_histograms_with_real_value_marked():
    doc = render_dashboard(make_run(), [make_idea()])
    # Gate 2 und Gate 4, je Desktop- und Handy-Variante
    assert doc.count('class="real-line"') == 4
    assert doc.count("echter Wert 0.93") == 4
    assert len(re.findall(r'<svg class="chart mob"[^>]*aria-label="Histogramm', doc)) == 2
    m = re.findall(r"<svg class=\"chart desk\"[^>]*aria-label=\"Histogramm[^\"]*\".*?</svg>", doc, flags=re.S)
    assert len(m) == 2
    for svg in m:
        assert 'viewBox="0 0 640 270"' in svg
        assert svg.count('class="bar"') >= 5
        assert "Anzahl" in svg and 'class="tick"' in svg
    # Bins: alle Permutationswerte gezaehlt
    total = sum(int(t) for t in re.findall(r"<title>[^<]*: (\d+)</title>", m[0]))
    assert total == 200


def test_histogram_real_outside_and_degenerate():
    svg = dashboard._histogram_svg([1.0, 1.0, 1.0], 1.0, "x")
    assert 'class="real-line"' in svg
    svg = dashboard._histogram_svg([0.0, 0.1], 5.0, "x")
    x = float(re.search(r'class="real-line" x1="([0-9.]+)"', svg).group(1))
    assert x == pytest.approx(640 - 18)  # Realwert = rechter Rand
    assert dashboard._histogram_svg([], 1.0, "x") == ""
    assert dashboard._histogram_svg([None, float("nan")], 1.0, "x") == ""


def test_equity_svg_with_folds_and_axes():
    doc = render_dashboard(make_run(), [make_idea()])
    assert len(re.findall(r'<svg class="chart mob"[^>]*aria-label="Walk-forward-Equity-Kurve"', doc)) == 1
    svgs = re.findall(r'<svg class="chart desk"[^>]*aria-label="Walk-forward-Equity-Kurve".*?</svg>', doc, flags=re.S)
    assert len(svgs) == 1
    svg = svgs[0]
    assert 'class="eq"' in svg and svg.count('class="fold"') == 2
    assert "2026-01-01" in svg and "Equity (Start = 1)" in svg
    assert "<th scope=\"col\">Fold</th>" in doc


def test_fold_table_truncated():
    idea = make_idea()
    idea["gates"][2]["wf"] = make_wf(n_folds=30)
    doc = render_dashboard(make_run(), [idea])
    assert "18 weitere Folds ausgelassen" in doc
    assert "30 Folds insgesamt" in doc


def test_heatmap_marks_choice_and_peak():
    doc = render_dashboard(make_run(), [make_idea()])
    # Wahl in Roh- und geglaetteter Tabelle markiert, Spitze nur in der Rohtabelle
    assert doc.count('class="hm chosen"') == 2 and doc.count('class="hm peak"') == 1
    assert "Wahl (Mitte des geglätteten Plateaus)" in doc and "rohe Spitze" in doc
    assert "<summary>Geglättete Werte (Grundlage der Wahl)</summary>" in doc
    assert "liegt hier am Gitterrand" not in doc
    idea = make_idea()
    idea["gates"][0]["sweep"]["at_border"] = True
    assert "liegt hier am Gitterrand; das echte Plateau kann außerhalb des Gitters liegen" in render_dashboard(make_run(), [idea])
    # 2D: Zeilen lookback, Spalten mult; Wahl = Zeile 20, Spalte 2.0 (Wert 0.9)
    assert re.search(r'<td class="hm chosen"[^>]*>0\.9<span', doc)
    assert re.search(r'<td class="hm peak"[^>]*>1\.6<span', doc)
    assert "lookback ↓ / mult →" in doc


def test_heatmap_axis_order_reconstructed():
    # Gitter-Reihenfolge (mult, lookback), aber Schluessel alphabetisch -> per chosen_params erkannt
    sw = make_sweep()
    sw["axes"] = {"a": [1, 2, 3], "b": [7, 8, 9]}
    sw["shape"] = [3, 3]
    sw["metric_grid"] = sw["pf_grid"] = sw["smoothed"] = [0.0] * 9
    sw["chosen_idx"] = 1  # Zelle (0, 1)
    sw["chosen_params"] = {"b": 7, "a": 2}  # erste Achse b, zweite a
    axes = dashboard._axes(sw, [3, 3], 1)
    assert [n for n, _ in axes] == ["b", "a"]
    # explizite Reihenfolge "axis_names" hat Vorrang
    sw["axis_names"] = ["a", "b"]
    assert [n for n, _ in dashboard._axes(sw, [3, 3], 1)] == ["a", "b"]


def test_heatmap_1d_and_3d():
    sw = make_sweep()
    sw.update(axes={"n": [5, 10, 15]}, shape=[3], metric_grid=[0.1, None, 0.3], pf_grid=[1, 1, 1],
              smoothed=[0.1, 0.2, 0.3], chosen_idx=2, peak_idx=2, chosen_params={"n": 15})
    h = dashboard._sweep_html(sw)
    assert "n/a" in h and 'class="hm chosen peak"' in h
    parse(h)
    sw.update(axes={"a": [1, 2], "b": [3, 4], "c": [5, 6]}, shape=[2, 2, 2], metric_grid=list(range(8)),
              pf_grid=[1] * 8, smoothed=[0] * 8, chosen_idx=5, peak_idx=7, chosen_params={"a": 2, "b": 3, "c": 6})
    h = dashboard._sweep_html(sw)
    assert 'class="heat list"' in h and h.count("<tr>") == 18  # roh + geglaettet
    parse(h)
    sw["shape"] = [3, 3]
    assert "Kein auswertbares" in dashboard._sweep_html(sw)


def test_footer_contract_lists():
    doc = full_doc()
    foot = doc[doc.index("<footer"):]
    assert "Das System KANN</h3>" in foot and "Das System KANN NICHT</h3>" in foot
    for item in dashboard.CONTRACT_CAN + dashboard.CONTRACT_CANNOT:
        assert "<li>%s</li>" % item.replace("„", "„") in foot
    assert "Kein Finanzrat" in foot
    assert "benutzte Out-of-sample-Daten wieder „frisch“ machen" in foot


def test_escaping():
    evil = "<b>x</b>&\"'"
    idea = make_idea(template=evil)
    idea["reason"] = "<script>alert(1)</script>"
    idea["gates"][0]["sweep"]["axes"] = {"<lb>": [10, 20, 30], "mult": [1.0, 1.5, 2.0, 2.5]}
    run = make_run(warnings=["<i>perm2 < 1000</i>"])
    run["symbols"] = ["A&B"]
    doc = render_dashboard(run, [idea])
    assert "<b>x</b>" not in doc and "&lt;b&gt;x&lt;/b&gt;&amp;&quot;&#x27;" in doc
    assert "<script" not in doc.lower()
    assert "&lt;i&gt;perm2 &lt; 1000&lt;/i&gt;" in doc and "A&amp;B" in doc
    assert "&lt;lb&gt;" in doc
    parse(doc)


def test_deterministic_and_write(tmp_path):
    a = full_doc()
    b = full_doc()
    assert a == b
    p = write_dashboard(tmp_path / "sub" / "dashboard.html", make_run(4, 1),
                        [make_idea(), idea_rejected_g2(), idea_insufficient(), idea_error()])
    raw = p.read_bytes()
    assert raw == a.encode("utf-8") and b"\r\n" not in raw


def test_empty_and_rejected_cases():
    for run, ideas in ((make_run(0, 0), []), ({}, None), (None, []), (make_run(1, 0), [idea_insufficient()]),
                       (make_run(1, 0), [idea_error()]), (make_run(1, 0), [idea_rejected_g2()])):
        doc = render_dashboard(run, ideas)
        parse(doc)
        assert "Das System KANN NICHT" in doc and "<script" not in doc.lower()
    doc = render_dashboard(make_run(0, 0), [])
    assert "keine Ideen getestet" in doc
    doc = render_dashboard(make_run(1, 0), [idea_insufficient()])
    assert doc.count("nicht erreicht") == 4 and "zu wenig Daten" in doc and "Keine Aufteilung" in doc
    assert 'class="real-line"' not in doc and 'class="eq"' not in doc


def test_spec_warnings_and_multiple_testing():
    doc = render_dashboard(make_run(5, 2, warnings=["perm2 = 100 < 1000 (SPEC)"]), [make_idea()])
    assert "Achtung: Lauf nicht SPEC-konform" in doc and "perm2 = 100 &lt; 1000 (SPEC)" in doc
    assert "<b>5</b> Ideen getestet, davon <b>2</b>" in doc
    assert "BTC|1h|2025-01-01..2026-11-30" in doc
    doc = render_dashboard(make_run(), [make_idea()])
    assert "Keine SPEC-Abweichungen" in doc and "Achtung" not in doc


def test_missing_values_never_zero():
    idea = make_idea()
    idea["gates"][0]["metrics"]["pf"] = None
    idea["n_bars"] = None
    doc = render_dashboard({"run_id": "x"}, [idea])
    assert "<dt>Profit-Faktor</dt><dd>n/a</dd>" in doc
    assert "<dt>Bars</dt><dd>n/a</dd>" in doc
    assert "<b>n/a</b> Ideen getestet" in doc


def test_number_formatting():
    assert dashboard._num(None) == "n/a" and dashboard._num(float("nan")) == "n/a"
    assert dashboard._num(True) == "ja" and dashboard._num(3) == "3"
    assert dashboard._num(1.23456) == "1.235" and dashboard._num(0.004975) == "0.004975"
    assert dashboard._pct(0.0612) == "+6.12 %" and dashboard._pct(None) == "n/a"
    assert dashboard._format_p(0.00999, 0.01) == "0.00999"
    assert dashboard._ts("2026-12-02T03:15:00Z") == "2026-12-02 03:15 UTC"
    assert dashboard._ts("2026-01-01T00:00:00+00:00") == "2026-01-01"


def test_review_texts():
    doc = render_dashboard(make_run(), [make_idea(), idea_insufficient(), idea_error()])
    fv = re.findall(r'<div class="fv">([^<]*)</div>', doc)
    assert fv == ["Bestanden (alle 4 Gates)", "Zu wenig Daten", "Fehler"]
    assert "Status: fehler" not in doc and doc.count("Status: insufficient_data") == 1
    assert "Sharpe-Quote (sharpe) der Permutationen" in doc
    assert "<dt>Zielgröße</dt><dd>Sharpe-Quote (sharpe)</dd>" in doc
    assert "<dt>Parameter (letzte Fold)</dt>" in doc
    folds = re.search(r'<table class="data folds">.*?</table>', doc, flags=re.S).group(0)
    assert re.findall(r"<tr><td>(\d+)</td>", folds) == ["1", "2", "3"]
    # Achsentitel faellt auf idea["objective"] zurueck
    idea = make_idea()
    idea["objective"] = "pf"
    del idea["gates"][1]["metrics"]["objective"]
    assert "Profit-Faktor (pf) der Permutationen" in render_dashboard(make_run(), [idea])
