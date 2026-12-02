"""Tests fuer ideas.py (SPEC §1 Ideen-Modul, §13): Pruefregeln, API-Aufruf mit Fake-Session
(kein echtes Netz), Fallback, Key-Schutz und Lauffaehigkeit der Ideen-Templates mit den Gates."""
from __future__ import annotations

import copy
import inspect
import json
import pickle
import types

import pytest

from strategy_desk import ideas, strategies
from strategy_desk.config import Config
from strategy_desk.data import Bars, make_synthetic
from strategy_desk.ideas import (FALLBACK_IDEAS, Idea, IdeaRejected, IdeasError, IdeaSet,
                                 generate_ideas, idea_template, request_ideas, validate_idea)

KEY = "sk-ant-TEST-geheim-0123456789abcdef"
BPD = 6


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("DESK_MODEL", raising=False)


def _cfg(tmp_path=None):
    cfg = Config()
    if tmp_path is not None:
        cfg.paths.root = tmp_path
    cfg.data.symbols = ["BTC", "ETH"]
    cfg.net.retry_pause = 0.0
    return cfg


def _good(**kw):
    raw = {"template": "tsmom", "edge": "Momentum haelt an.",
           "who_loses": "Contrarian-Haendler, die zu frueh gegen den Trend wetten.",
           "axes": {"n": [20, 10, 30]}, "symbols": ["btc"]}
    raw.update(kw)
    return raw


# ---------------------------------------------------------------------------
# Fake-HTTP
# ---------------------------------------------------------------------------
class FakeResp:
    def __init__(self, status, payload=None, headers=None, text=None):
        self.status_code = status
        self._payload = payload
        self.headers = headers or {}
        self.text = text if text is not None else json.dumps(payload)

    def json(self):
        if isinstance(self._payload, Exception):
            raise self._payload
        return self._payload


class FakeSession:
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []

    def post(self, url, headers=None, json=None, timeout=None):
        self.calls.append({"url": url, "headers": dict(headers or {}), "json": copy.deepcopy(json),
                           "timeout": timeout})
        r = self.responses.pop(0)
        if isinstance(r, Exception):
            raise r
        return r

    def get(self, *a, **k):  # pragma: no cover - darf nie benutzt werden
        raise AssertionError("GET nicht erwartet")


def _ok(ideas_list, stop="end_turn", model="claude-sonnet-5-5"):
    return FakeResp(200, {"id": "msg_1", "type": "message", "model": model, "stop_reason": stop,
                          "content": [{"type": "text", "text": json.dumps({"ideas": ideas_list})}]})


# ---------------------------------------------------------------------------
# Fallback-Liste und validate_idea
# ---------------------------------------------------------------------------
def test_fallback_ideas_all_valid_and_cover_all_templates():
    assert len(FALLBACK_IDEAS) >= 6
    got = [validate_idea(r, i, source="fallback") for i, r in enumerate(FALLBACK_IDEAS, start=1)]
    assert {g.template for g in got} == set(strategies.names())
    assert [g.id for g in got][:3] == ["f01", "f02", "f03"]
    for g, raw in zip(got, FALLBACK_IDEAS):
        assert g.source == "fallback" and g.symbols == [] and raw["edge"].isascii() and raw["who_loses"].isascii()
        for k, vals in g.axes.items():
            lo, hi = strategies.get(g.template).bounds(k)
            assert vals == sorted(set(vals)) and lo <= vals[0] and vals[-1] <= hi


def test_validate_normalizes():
    idea = validate_idea(_good(axes={"n": [30, 10.0, 10, 20]}, symbols=[" btc ", "BTC", "eth"]), 3)
    assert idea.id == "i03" and idea.source == "api"
    assert idea.axes == {"n": [10, 20, 30]} and all(type(v) is int for v in idea.axes["n"])
    assert idea.symbols == ["BTC", "ETH"]
    z = validate_idea({"template": "zscore_revert", "edge": "x", "who_loses": "Ungeduldige Market-Order-Geber",
                       "axes": {"n": [20], "z": [2]}, "symbols": []}, 1)
    assert z.axes == {"n": [20], "z": [2.0]} and type(z.axes["z"][0]) is float


@pytest.mark.parametrize("raw, part", [
    (_good(template="magic_ai"), "unbekanntes Template 'magic_ai'"),
    ({k: v for k, v in _good().items() if k != "template"}, "unbekanntes Template"),
    ({k: v for k, v in _good().items() if k != "who_loses"}, "kein nennbarer Verlierer = kein Edge"),
    (_good(who_loses=""), "kein nennbarer Verlierer = kein Edge"),
    (_good(who_loses="   "), "kein nennbarer Verlierer = kein Edge"),
    (_good(who_loses="Der Markt."), "kein nennbarer Verlierer = kein Edge"),
    (_good(who_loses="other traders"), "kein nennbarer Verlierer = kein Edge"),
    (_good(who_loses="NIEMAND"), "kein nennbarer Verlierer = kein Edge"),
    (_good(who_loses="Kleinanleger"), "kein nennbarer Verlierer = kein Edge"),  # < 15 Zeichen
    (_good(who_loses=None), "kein nennbarer Verlierer = kein Edge"),
    (_good(edge="  "), "edge"),
    (_good(sharpe=1.8), "Idee enthaelt Kennzahlen - das Modell rechnet nie (SPEC 1)"),
    (_good(profit_factor=1.4), "Idee enthaelt Kennzahlen - das Modell rechnet nie (SPEC 1)"),
    (_good(Expected_Return=0.2), "Idee enthaelt Kennzahlen - das Modell rechnet nie (SPEC 1)"),
    (_good(axes={}), "Achse 'n' fehlt"),
    (_good(axes={"n": [10], "fast": [5]}), "unbekannte Achse 'fast'"),
    (_good(axes={"n": []}), "Achse 'n' ist leer"),
    (_good(axes={"n": [10, 400]}), "Achse 'n': Wert 400 ausserhalb des erlaubten Bereichs [5, 250]"),
    (_good(axes={"n": [2]}), "Achse 'n': Wert 2 ausserhalb"),
    (_good(axes={"n": [10, 12.5]}), "Achse 'n': Wert 12.5 muss ganzzahlig sein"),
    (_good(axes={"n": ["10"]}), "Achse 'n': Wert"),
    (_good(axes={"n": [True]}), "Achse 'n': Wert"),
    (_good(axes={"n": 10}), "Achse 'n': Werteliste erwartet"),
    (_good(axes={"n": list(range(10, 22))}), "zu viele Werte"),
    (_good(symbols="BTC"), "symbols muss eine Liste von Texten sein"),
    (_good(symbols=["BTC", 3]), "symbols muss eine Liste von Texten sein"),
    ("keine Idee", "kein Objekt"),
])
def test_validate_rejects(raw, part):
    with pytest.raises(IdeaRejected) as ei:
        validate_idea(raw, 1)
    assert part in ei.value.reason and ei.value.reason.isascii()


def test_float_axis_bounds_message():
    raw = {"template": "ema_cross", "edge": "x", "who_loses": "Spaete Gegentrend-Haendler am Hoch",
           "axes": {"fast": [10], "mult": [1.0]}, "symbols": []}
    with pytest.raises(IdeaRejected, match=r"Achse 'mult': Wert 1.0 ausserhalb des erlaubten Bereichs \[1.5, 5.0\]"):
        validate_idea(raw, 1)


# ---------------------------------------------------------------------------
# request_ideas / generate_ideas mit Fake-Session
# ---------------------------------------------------------------------------
def test_request_headers_and_body(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", KEY)
    monkeypatch.setenv("DESK_MODEL", "claude-test-model")
    s = FakeSession([_ok([_good()])])
    out = request_ideas(3, _cfg(), session=s, sleep=lambda x: None)
    assert out == [_good()]
    (call,) = s.calls
    assert call["url"] == "https://api.anthropic.com/v1/messages"
    h = call["headers"]
    assert h["x-api-key"] == KEY and h["anthropic-version"] == "2026-10-21"
    assert h["content-type"] == "application/json" and h["anthropic-beta"] == "server-side-fallback-2026-07-01"
    b = call["json"]
    assert b["model"] == "claude-test-model" and b["max_tokens"] == 16000 and b["fallbacks"] == "default"
    for banned in ("temperature", "top_p", "top_k", "thinking"):
        assert banned not in b
    assert [m["role"] for m in b["messages"]] == ["user"]  # kein Prefill
    msg = b["messages"][0]["content"]
    assert "genau 3" in msg and "BTC, ETH" in msg and "Du rechnest nichts" in msg
    assert "Du rechnest nichts" in b["system"]
    fmt = b["output_config"]["format"]
    assert fmt["type"] == "json_schema"
    item = fmt["schema"]["properties"]["ideas"]["items"]
    assert item["properties"]["template"]["enum"] == strategies.names()
    assert set(item["required"]) == {"template", "edge", "who_loses", "axes", "symbols"}
    assert "minimum" not in json.dumps(fmt["schema"])
    assert KEY not in json.dumps(b)


def test_default_model(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", KEY)
    s = FakeSession([_ok([_good()])])
    request_ideas(1, _cfg(), session=s, sleep=lambda x: None)
    assert s.calls[0]["json"]["model"] == "claude-sonnet-5-5"


def test_retry_529_and_429_with_retry_after(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", KEY)
    slept = []
    s = FakeSession([FakeResp(529, {"type": "error", "error": {"type": "overloaded_error", "message": "x"}}),
                     FakeResp(429, {"error": {"type": "rate_limit_error", "message": "y"}},
                              headers={"Retry-After": "7"}),
                     ConnectionError("reset"),
                     _ok([_good()])])
    assert request_ideas(1, _cfg(), session=s, sleep=slept.append) == [_good()]
    assert len(s.calls) == 4 and 7.0 in slept and len(slept) == 3


def test_retries_exhausted_and_non_retry_status(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", KEY)
    s = FakeSession([FakeResp(503, {})] * 4)
    with pytest.raises(IdeasError, match=r"api.anthropic.com/v1/messages.*503"):
        request_ideas(1, _cfg(), session=s, sleep=lambda x: None)
    assert len(s.calls) == 4
    s = FakeSession([FakeResp(400, {"error": {"type": "invalid_request_error", "message": "bad"}})])
    with pytest.raises(IdeasError, match=r"HTTP-Status 400 - invalid_request_error: bad"):
        request_ideas(1, _cfg(), session=s, sleep=lambda x: None)
    assert len(s.calls) == 1


@pytest.mark.parametrize("resp, part", [
    (_ok([], stop="refusal"), "abgelehnt (refusal)"),
    (_ok([_good()], stop="max_tokens"), "max_tokens"),
    (FakeResp(200, {"stop_reason": "end_turn", "content": [{"type": "text", "text": "{kaputt"}]}), "kein gueltiges JSON"),
    (FakeResp(200, {"stop_reason": "end_turn", "content": [{"type": "text", "text": "[1, 2]"}]}), "ideas"),
    (FakeResp(200, {"stop_reason": "end_turn", "content": []}), "Text-Block"),
])
def test_bad_answers_raise_and_fall_back(monkeypatch, resp, part):
    monkeypatch.setenv("ANTHROPIC_API_KEY", KEY)
    with pytest.raises(IdeasError, match=part.replace("(", r"\(").replace(")", r"\)")):
        request_ideas(1, _cfg(), session=FakeSession([resp]), sleep=lambda x: None)
    logs = []
    s = FakeSession([resp])
    res = generate_ideas(2, _cfg(), session=s, log=logs.append)
    assert res.source == "fallback" and [i.id for i in res.ideas] == ["f01", "f02"]
    assert "eingebaute Ideenliste" in res.notice and part.split(" ")[0] in res.notice
    assert any("eingebaute" in line for line in logs)


def test_first_text_block_used(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", KEY)
    data = {"stop_reason": "end_turn", "model": "m-x",
            "content": [{"type": "thinking", "thinking": "..."},
                        {"type": "text", "text": json.dumps({"ideas": [_good()]})},
                        {"type": "text", "text": "{kaputt"}]}
    res = generate_ideas(1, _cfg(), session=FakeSession([FakeResp(200, data)]))
    assert res.source == "api" and res.model == "m-x" and res.ideas[0].id == "i01"


def test_no_key_no_network():
    class Boom:
        def post(self, *a, **k):
            raise AssertionError("Netzaufruf ohne Key")

    res = generate_ideas(3, _cfg(), session=Boom())
    assert res.source == "fallback" and res.model is None and len(res.ideas) == 3
    assert res.notice == "kein ANTHROPIC_API_KEY - eingebaute Ideenliste"
    with pytest.raises(IdeasError):
        request_ideas(1, _cfg(), session=Boom())


def test_api_ideas_validated_rejected_logged(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", KEY)
    raws = [_good(), _good(template="nope"), _good(who_loses="der markt"), _good(sharpe=2.0),
            _good(axes={"n": [10, 20, 30]}, symbols=["BTC"]),  # Duplikat von Idee 1
            _good(axes={"n": [50]}), _good(axes={"n": [80]})]
    logs = []
    res = generate_ideas(2, _cfg(), session=FakeSession([_ok(raws)]), log=logs.append)
    assert res.source == "api" and [i.id for i in res.ideas] == ["i01", "i06"]
    reasons = [r.reason for r in res.rejected]
    assert len(reasons) == 5
    assert "unbekanntes Template 'nope'" in reasons[0]
    assert "kein nennbarer Verlierer = kein Edge" in reasons[1]
    assert "das Modell rechnet nie" in reasons[2]
    assert "doppelte Idee" in reasons[3] and "ueberzaehlig" in reasons[4]
    assert res.rejected[0].raw["template"] == "nope"
    assert sum("verworfen" in line for line in logs) == 5
    text = ideas.format_ideas(res)
    assert text.isascii() and "i06" in text and "unbekanntes Template 'nope'" in text and "Quelle: api" in text


def test_all_api_ideas_invalid_falls_back(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", KEY)
    res = generate_ideas(2, _cfg(), session=FakeSession([_ok([_good(template="x")])]))
    assert res.source == "fallback" and len(res.ideas) == 2 and len(res.rejected) == 1
    assert "keine gueltige Idee" in res.notice


def test_key_never_leaks(monkeypatch, tmp_path):
    monkeypatch.setenv("ANTHROPIC_API_KEY", KEY)
    leaky = [
        FakeResp(401, {"error": {"type": "authentication_error", "message": "invalid x-api-key " + KEY}}),
        FakeResp(403, ValueError("kein json"), text="denied for " + KEY),
    ]
    for r in leaky:
        with pytest.raises(IdeasError) as ei:
            request_ideas(1, _cfg(), session=FakeSession([r]), sleep=lambda x: None)
        assert KEY not in str(ei.value) and KEY not in repr(ei.value) and "***" in str(ei.value)
    s = FakeSession([ConnectionError("proxy said %s" % KEY)] * 4)
    with pytest.raises(IdeasError) as ei:
        request_ideas(1, _cfg(), session=s, sleep=lambda x: None)
    assert KEY not in str(ei.value)
    logs = []
    cfg = _cfg(tmp_path)
    res = generate_ideas(2, cfg, session=FakeSession([leaky[0]]), log=logs.append)
    path = ideas.save_ideas(cfg, res)
    blob = "\n".join(logs) + ideas.format_ideas(res) + repr(res) + (res.notice or "") + path.read_text("utf-8")
    assert KEY not in blob and "401" in res.notice


def test_generate_rejects_bad_n():
    for bad in (0, -1, True, 2.0):
        with pytest.raises(ValueError):
            generate_ideas(bad, _cfg())


def test_save_and_format(tmp_path):
    cfg = _cfg(tmp_path)
    res = generate_ideas(4, cfg)
    res.rejected.append(ideas.Rejected(raw={"template": "x", "edge": "ä"}, reason="unbekanntes Template 'x'"))
    p = ideas.save_ideas(cfg, res)
    assert p == tmp_path / "state" / "ideas_latest.json"
    doc = json.loads(p.read_text(encoding="utf-8"))
    assert doc["schema"] == 1 and doc["source"] == "fallback" and len(doc["ideas"]) == 4
    assert doc["ideas"][0]["id"] == "f01" and doc["rejected"][0]["raw"]["edge"] == "ä"
    assert not [x for x in p.parent.iterdir() if x.suffix == ".tmp"]
    text = ideas.format_ideas(res)
    assert text.isascii() and "Quelle: fallback" in text and "f04" in text and "Verworfen:" in text


# ---------------------------------------------------------------------------
# idea_template mit den echten Gates
# ---------------------------------------------------------------------------
def _gate_cfg(tmp_path, workers=1):
    cfg = _cfg(tmp_path)
    cfg.train_days = 120
    cfg.gates.wf_min_days = 30
    cfg.perm2, cfg.perm4, cfg.workers = 100, 20, workers
    cfg.validate()
    g = cfg.gates
    g.g1_min_pf, g.g1_min_sharpe, g.g1_min_trades, g.g1_max_pf, g.g1_max_sharpe = 0.0, -99.0, 1, 99.0, 99.0
    g.g3_min_pf, g.g3_min_sharpe, g.g3_min_profitable_folds = 0.0, -99.0, 0.0
    g.g2_alpha, g.chunk_size = 0.99, 10
    cfg.sweep.min_frac_pf_gt_1 = 0.0
    cfg.sweep.min_plateau_ratio = 0.0
    return cfg


def _idea():
    return validate_idea({"template": "tsmom", "edge": "Momentum haelt an.",
                          "who_loses": "Contrarian-Haendler, die zu frueh gegen den Trend wetten.",
                          "axes": {"n": [30, 10, 20]}, "symbols": []}, 7)


def test_idea_template_fields_and_pickle():
    t = idea_template(_idea())
    assert t.name == "tsmom@i07" and t.axes == {"n": (10, 20, 30)} and t.defaults == {"n": 20}
    assert t.edge == "Momentum haelt an." and t.who_loses.startswith("Contrarian")
    assert t.positions is strategies.get("tsmom").positions and "tsmom@i07" not in strategies.REGISTRY
    t2 = pickle.loads(pickle.dumps(t))
    assert t2.name == t.name and t2.axes == t.axes and t2.defaults == t.defaults
    e = idea_template(validate_idea(FALLBACK_IDEAS[0], 1, source="fallback"))
    assert e.name == "ema_cross@f01" and e.defaults == {"fast": 13, "mult": 2.5}
    for i, raw in enumerate(FALLBACK_IDEAS, start=1):  # alle Fallback-Ideen ergeben gueltige Templates
        tpl = idea_template(validate_idea(raw, i, source="fallback"))
        assert len(tpl.grid()[0]) <= ideas.MAX_GRID_CELLS


def _sig(res):
    out = []
    for g in res:
        pv = None if g.perm_values is None else [float(x) for x in g.perm_values]
        out.append((g.gate, g.passed, g.p_value, pv, g.chosen_params))
    return out


def test_idea_template_runs_through_gates(tmp_path):
    from strategy_desk import gates, split

    bars = Bars(make_synthetic("4h", (120 + 60) * BPD, 3, 0.8), "BTC", "4h", "synthetic")
    tpl = idea_template(_idea())
    cfg1 = _gate_cfg(tmp_path / "a", workers=1)
    sp = split.split_dev_wf(bars, cfg1.train_days, cfg1.gates.wf_min_days)
    r1 = gates.run_gates(bars, sp, tpl, cfg1, progress=False)
    assert [g.gate for g in r1] == [1, 2, 3, 4]
    assert r1[0].chosen_params["n"] in (10, 20, 30) and r1[3].n_perm_done == 20
    r2 = gates.run_gates(bars, sp, tpl, _gate_cfg(tmp_path / "b", workers=2), progress=False)  # spawn-Pool
    assert _sig(r1) == _sig(r2)


def test_idea_template_with_run_research(tmp_path):
    from strategy_desk import research

    if "templates" not in inspect.signature(research.run_research).parameters:
        pytest.skip("research.run_research(templates=...) noch nicht vorhanden")
    bars = Bars(make_synthetic("4h", (120 + 60) * BPD, 3, 0.8), "BTC", "4h", "synthetic")
    tpl = idea_template(_idea())
    res = research.run_research("BTC", _gate_cfg(tmp_path), bars=bars, progress=False,
                                templates=[tpl], record_usage=False)
    assert [r.template for r in res] == ["tsmom@i07"]
    assert not res[0].is_error and res[0].who_loses.startswith("Contrarian")


# ---------------------------------------------------------------------------
# Pruefer-Funde M1/K1/K2: praeparierte Antworten, Kennzahl-Schreibweisen, Textgrenzen
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("raw, part", [
    (_good(**{"Sharpe Ratio": 2.1}), "das Modell rechnet nie (SPEC 1)"),
    (_good(**{"profit-factor": 1.5}), "das Modell rechnet nie (SPEC 1)"),
    (_good(**{"expected return": 0.3}), "das Modell rechnet nie (SPEC 1)"),
    (_good(**{"max-drawdown": 0.1}), "das Modell rechnet nie (SPEC 1)"),
    (_good(notes={"sharpe": 3}), "das Modell rechnet nie (SPEC 1)"),
    (_good(notes=[{"x": {"Win Rate": 0.6}}]), "das Modell rechnet nie (SPEC 1)"),
    (_good(notes="ohne Zahlen"), "unerlaubtes Feld 'notes' - das Modell liefert nur Ideen, keine Kennzahlen (SPEC 1)"),
    (_good(id="i99"), "unerlaubtes Feld 'id'"),
    (_good(edge="x" * 501), "edge zu lang (501 > 500 Zeichen)"),
    (_good(who_loses="Haendler, die zu frueh " + "y" * 500), "who_loses zu lang"),
    (_good(edge="Momentum\nhaelt an"), "edge enthaelt Steuerzeichen (U+000A)"),
    (_good(who_loses="Contrarian-Haendler,\x1b[31m die verlieren"), "who_loses enthaelt Steuerzeichen (U+001B)"),
    (_good(who_loses="Contrarian-Haendler​ die zu frueh wetten"), "who_loses enthaelt Steuerzeichen (U+200B)"),
    (_good(axes={"n": [10 ** 400]}), "Achse 'n': Wert"),
    (_good(axes={"n": [-(10 ** 400)]}), "Achse 'n': Wert"),
    (_good(axes={"n": [10 ** 13]}), "Achse 'n': Wert"),
])
def test_validate_rejects_review(raw, part):
    with pytest.raises(IdeaRejected) as ei:
        validate_idea(raw, 1)
    assert part in ei.value.reason and ei.value.reason.isascii()


def test_text_limits_ok_at_boundary():
    idea = validate_idea(_good(edge="e" * 500, who_loses="  Contrarian-Haendler, die zu frueh wetten.\n"), 1)
    assert len(idea.edge) == 500 and idea.who_loses.endswith("wetten.")


def _api_raw(text_obj=None, content=None):
    data = {"stop_reason": "end_turn", "model": "m"}
    data["content"] = content if content is not None else [{"type": "text", "text": text_obj}]
    return FakeResp(200, data)


@pytest.mark.parametrize("resp", [
    _api_raw('{"ideas": [{"template": "tsmom", "edge": "e", "who_loses": "Contrarian-Haendler gegen den Trend",'
             ' "axes": {"n": [%s]}, "symbols": []}]}' % ("9" * 400)),
    _api_raw(content="kein list"),
    _api_raw(content={"type": "text"}),
    _api_raw(content=[None, 3, {"type": "text", "text": None}]),
    FakeResp(200, {"stop_reason": "end_turn", "content": [{"type": "text", "text": '{"ideas": [1, null, "x", []]}'}]}),
])
def test_prepared_answers_never_crash(monkeypatch, resp):
    monkeypatch.setenv("ANTHROPIC_API_KEY", KEY)
    res = generate_ideas(2, _cfg(), session=FakeSession([resp]))
    assert res.source == "fallback" and [i.id for i in res.ideas] == ["f01", "f02"]
    assert "eingebaute Ideenliste" in res.notice


def test_unexpected_exceptions_fall_back(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", KEY)

    class Weird:
        def post(self, *a, **k):
            return types.SimpleNamespace(status_code="kaputt", headers={})  # int("kaputt") -> ValueError

    res = generate_ideas(1, _cfg(), session=Weird())
    assert res.source == "fallback" and "ValueError" in res.notice and len(res.ideas) == 1

    def boom(*a, **k):
        raise RuntimeError("validate kaputt " + KEY)

    good = _ok([_good(), _good(axes={"n": [50]})])
    calls = {"n": 0}
    real = ideas.validate_idea

    def flaky(raw, idx, source="api"):
        calls["n"] += 1
        if calls["n"] == 1:
            boom()
        return real(raw, idx, source=source)

    monkeypatch.setattr(ideas, "validate_idea", flaky)
    res = generate_ideas(2, _cfg(), session=FakeSession([good]))
    assert res.source == "api" and [i.id for i in res.ideas] == ["i02"]
    assert res.rejected[0].reason.startswith("Pruefung fehlgeschlagen (RuntimeError")


def test_nightly_level_gets_fallback_on_prepared_answer(monkeypatch, tmp_path, capsys):
    """Nachtlauf-Ebene (nightly --show-ideas): praeparierte API-Antwort -> eingebaute Liste, Exit 0."""
    from strategy_desk import cli, net

    monkeypatch.setenv("ANTHROPIC_API_KEY", KEY)
    bad = _api_raw('{"ideas": [{"template": "tsmom", "edge": "e", "who_loses": "Contrarian-Haendler x",'
                   ' "axes": {"n": [%s]}, "symbols": []}]}' % ("9" * 400))
    sess = FakeSession([bad])
    monkeypatch.setattr(net, "default_session", lambda: sess)
    assert cli.main(["nightly", "--show-ideas", "--ideas", "3", "--root", str(tmp_path)]) == 0
    cap = capsys.readouterr()
    assert len(sess.calls) == 1 and KEY not in cap.out + cap.err
    doc = json.loads((tmp_path / "state" / "ideas_latest.json").read_text(encoding="utf-8"))
    assert doc["source"] == "fallback" and [i["id"] for i in doc["ideas"]] == ["f01", "f02", "f03"]
