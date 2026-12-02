"""Tests fuer oos_usage.py (OOS-Nutzungszaehler gegen Multiple Testing, SPEC §13)."""
from __future__ import annotations

import json
import os
import types

import pandas as pd
import pytest

from strategy_desk import oos_usage
from strategy_desk.config import Config
from strategy_desk.net import DataError
from strategy_desk.oos_usage import (OOSUsageError, UsageState, format_state, load_usage, lookup,
                                     record, save_usage, state_for, usage_path, warning_lines,
                                     window_key)

T0 = pd.Timestamp("2024-01-01 00:00", tz="UTC")
T1 = pd.Timestamp("2025-01-01 20:00", tz="UTC")


def _key(source="synthetic", symbol="BTC", tf="4h", start=T0, end=T1):
    return window_key(source, symbol, tf, start, end)


# ---------------------------------------------------------------------------
# Schluessel
# ---------------------------------------------------------------------------
def test_window_key_format():
    assert _key() == "synthetic|BTC|4h|2024-01-01T00:00:00Z|2025-01-01T20:00:00Z"
    # ohne Zeitzone = UTC; andere Zeitzone wird nach UTC umgerechnet
    naive = window_key("binance_perp", "ETH", "1h", pd.Timestamp("2024-01-01"), "2024-06-01 12:00")
    assert naive == "binance_perp|ETH|1h|2024-01-01T00:00:00Z|2024-06-01T12:00:00Z"
    berlin = pd.Timestamp("2024-01-01 01:00", tz="Europe/Berlin")
    assert window_key("s", "X", "4h", berlin, T1).split("|")[3] == "2024-01-01T00:00:00Z"
    assert window_key("s", "A|B", "4h", T0, T1).split("|")[1] == "A_B"  # Trenner nie im Teil
    with pytest.raises(ValueError):
        window_key("", "BTC", "4h", T0, T1)
    with pytest.raises(ValueError):
        window_key("s", "BTC", "4h", pd.NaT, T1)


def test_parse_key_roundtrip_and_invalid():
    src, sym, tf, start, end = oos_usage.parse_key(_key())
    assert (src, sym, tf, start, end) == ("synthetic", "BTC", "4h", T0, T1)
    assert oos_usage.parse_key("a|b|c") is None
    assert oos_usage.parse_key("a|b|c|keinDatum|2024-01-01T00:00:00Z") is None


def test_split_key_and_usage_path(tmp_path):
    bars = types.SimpleNamespace(source="synthetic", symbol="BTC", tf="4h")
    split = types.SimpleNamespace(wf_start_time=T0, wf_end_time=T1)
    assert oos_usage.split_key(bars, split) == _key()
    cfg = Config()
    cfg.paths.root = tmp_path
    assert usage_path(cfg) == tmp_path / "state" / "oos_usage.json"
    assert usage_path(tmp_path) == tmp_path / "oos_usage.json"


# ---------------------------------------------------------------------------
# Zaehlen, Persistenz
# ---------------------------------------------------------------------------
def test_missing_file_is_empty(tmp_path):
    p = tmp_path / "state" / "oos_usage.json"
    assert load_usage(p) == {}
    st = lookup(p, _key())
    assert st.count == 0 and st.templates == [] and st.overlap_count == 0 and warning_lines(st) == []
    assert not p.exists()  # Lesen legt nichts an


def test_record_increments_and_persists(tmp_path):
    p = tmp_path / "state" / "oos_usage.json"  # Ordner wird angelegt
    k = _key()
    st1 = record(p, k, "tsmom", now_utc="2026-12-01T21:00:00Z")
    assert st1.count == 1 and st1.templates == ["tsmom"] and st1.path == p
    assert st1.first_utc == st1.last_utc == "2026-12-01T21:00:00Z"
    st2 = record(p, k, "donchian", now_utc="2026-12-01T22:00:00Z")
    st3 = record(p, k, "tsmom", now_utc="2026-12-02T21:00:00Z")  # Wiederholung zaehlt auch
    assert (st2.count, st3.count) == (2, 3)
    assert st3.templates == ["tsmom", "donchian"]
    assert st3.first_utc == "2026-12-01T21:00:00Z" and st3.last_utc == "2026-12-02T21:00:00Z"
    # frisch von der Platte gelesen (z. B. naechster Lauf) -> derselbe Stand
    data = json.loads(p.read_text(encoding="utf-8"))
    assert data == {k: {"count": 3, "templates": ["tsmom", "donchian"],
                        "first_utc": "2026-12-01T21:00:00Z", "last_utc": "2026-12-02T21:00:00Z"}}
    again = lookup(p, k)
    assert (again.count, again.templates) == (3, ["tsmom", "donchian"])
    # anderes Fenster ist unabhaengig
    other = _key(symbol="ETH")
    assert record(p, other, "tsmom").count == 1 and lookup(p, k).count == 3
    assert sorted(load_usage(p)) == sorted([k, other])


def test_record_default_timestamp(tmp_path):
    st = record(tmp_path / "u.json", _key(), "tsmom")
    assert len(st.first_utc) == 20 and st.first_utc.endswith("Z") and st.first_utc[10] == "T"


def test_file_is_utf8_json_and_no_temp_left(tmp_path):
    p = tmp_path / "oos_usage.json"
    record(p, _key(), "tsmom")
    raw = p.read_bytes()
    raw.decode("utf-8")
    assert raw.endswith(b"\n")
    assert [x.name for x in tmp_path.iterdir()] == ["oos_usage.json"]


# ---------------------------------------------------------------------------
# Atomar schreiben, kaputte Datei
# ---------------------------------------------------------------------------
def test_atomic_write_keeps_old_file_on_error(tmp_path, monkeypatch):
    p = tmp_path / "oos_usage.json"
    record(p, _key(), "tsmom")
    before = p.read_bytes()

    def broken_replace(src, dst):
        raise OSError("Platte voll")

    monkeypatch.setattr(oos_usage.os, "replace", broken_replace)
    with pytest.raises(OOSUsageError, match="Platte voll") as info:
        record(p, _key(), "donchian")
    assert "konnte nicht gespeichert werden" in str(info.value)
    assert p.read_bytes() == before  # alte Datei unveraendert
    assert [x.name for x in tmp_path.iterdir()] == ["oos_usage.json"]  # temp-Datei entfernt


def test_atomic_write_uses_replace_in_same_dir(tmp_path, monkeypatch):
    calls = []
    real = os.replace

    def spy(src, dst):
        calls.append((os.path.dirname(src), str(dst)))
        assert os.path.exists(src)
        real(src, dst)

    monkeypatch.setattr(oos_usage.os, "replace", spy)
    p = tmp_path / "oos_usage.json"
    save_usage(p, {_key(): {"count": 1, "templates": [], "first_utc": "", "last_utc": ""}})
    assert calls == [(str(tmp_path), str(p))]


@pytest.mark.parametrize("content", [
    b"{kaputt",
    b"",
    b"[1, 2]",
    b'{"k": 5}',
    b'{"k": {"count": -1}}',
    b'{"k": {"count": "3"}}',
    b'{"k": {"count": true}}',
    b'{"k": {"templates": []}}',
    b'{"k": {"count": 1, "templates": "tsmom"}}',
    b'{"k": {"count": 1, "first_utc": 5}}',
    b"\xff\xfe\x00",
])
def test_broken_file_clear_error_and_untouched(tmp_path, content):
    p = tmp_path / "oos_usage.json"
    p.write_bytes(content)
    with pytest.raises(OOSUsageError) as info:
        load_usage(p)
    msg = str(info.value)
    msg.encode("ascii")
    assert str(p) in msg and "beschaedigt" in msg and "NICHT veraendert" in msg
    assert isinstance(info.value, DataError)
    with pytest.raises(OOSUsageError):
        record(p, _key(), "tsmom")
    assert p.read_bytes() == content  # nie still ueberschrieben
    assert [x.name for x in tmp_path.iterdir()] == ["oos_usage.json"]


def test_unknown_keys_tolerated(tmp_path):
    p = tmp_path / "oos_usage.json"
    p.write_text(json.dumps({"alt-format": {"count": 4}}), encoding="utf-8")
    st = record(p, _key(), "tsmom")
    assert st.count == 1 and st.overlap_count == 1
    assert load_usage(p)["alt-format"] == {"count": 4}


# ---------------------------------------------------------------------------
# Ueberlappende Fenster, Warnungen, Ausgabe
# ---------------------------------------------------------------------------
def test_overlap_counts_same_source_and_symbol():
    k = _key()
    later = _key(end=T1 + pd.Timedelta(days=1))           # nachgeladen: gleicher Start, laenger
    other_tf = _key(tf="1h", start=T0 + pd.Timedelta(days=30))  # gleiche Marktdaten, anderer tf
    before = _key(start=T0 - pd.Timedelta(days=400), end=T0 - pd.Timedelta(hours=4))  # disjunkt
    touching = _key(start=T1, end=T1 + pd.Timedelta(days=10))  # beruehrt die letzte Bar
    other_sym = _key(symbol="ETH")
    other_src = _key(source="binance_perp")
    data = {x: {"count": c} for x, c in [(k, 2), (later, 3), (other_tf, 1), (before, 7), (touching, 1),
                                         (other_sym, 5), (other_src, 6)]}
    st = state_for(data, k)
    assert st.count == 2 and st.overlap_count == 2 + 3 + 1 + 1 and st.overlap_windows == 4
    lines = warning_lines(st)
    assert lines == ["ACHTUNG Multiple Testing: auf diesem OOS-Fenster wurden bereits 2 Ideen bewertet",
                     "ACHTUNG Multiple Testing: auf ueberlappenden OOS-Fenstern (synthetic BTC, 4 Fenster) "
                     "wurden insgesamt 7 Ideen bewertet"]
    # neues Fenster (noch nicht gezaehlt), aber ueberlappend bewertet -> nur die zweite Warnung
    fresh = state_for(data, _key(end=T1 + pd.Timedelta(days=2)))
    assert fresh.count == 0 and fresh.overlap_count == 7
    assert len(warning_lines(fresh)) == 1 and "insgesamt 7 Ideen" in warning_lines(fresh)[0]


def test_warning_threshold_count_gt_1():
    base = dict(key=_key(), source="synthetic", symbol="BTC", tf="4h", wf_start="a", wf_end="b")
    assert warning_lines(None) == []
    assert warning_lines(UsageState(count=0, overlap_count=0, **base)) == []
    assert warning_lines(UsageState(count=1, overlap_count=1, overlap_windows=1, **base)) == []
    two = warning_lines(UsageState(count=2, overlap_count=2, overlap_windows=1, **base))
    assert two == ["ACHTUNG Multiple Testing: auf diesem OOS-Fenster wurden bereits 2 Ideen bewertet"]
    labelled = warning_lines(UsageState(count=3, overlap_count=3, overlap_windows=1, **base), label="BTC 4h")
    assert labelled == ["ACHTUNG Multiple Testing (BTC 4h): auf diesem OOS-Fenster wurden bereits 3 Ideen bewertet"]


def test_format_state():
    st = state_for({_key(): {"count": 2, "templates": ["tsmom", "donchian"], "first_utc": "2026-12-01T21:00:00Z",
                             "last_utc": "2026-12-02T21:00:00Z"}}, _key())
    text = format_state(st)
    text.encode("ascii")
    assert text == ("synthetic BTC 4h, OOS 2024-01-01T00:00:00Z .. 2025-01-01T20:00:00Z: 2 Idee(n) bewertet "
                    "(tsmom, donchian), erste Bewertung 2026-12-01T21:00:00Z")
    empty = state_for({}, _key())
    assert format_state(empty).endswith(": 0 Idee(n) bewertet (-)")


def test_invalid_key_rejected(tmp_path):
    with pytest.raises(ValueError):
        record(tmp_path / "u.json", "kein-schluessel", "tsmom")
    with pytest.raises(ValueError):
        state_for({}, "kein-schluessel")
    assert not (tmp_path / "u.json").exists()
