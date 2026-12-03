"""Tests fuer strategy_desk.selftest (Phase 8): die 6 Pflichttests aus SPEC §11 per pytest.

Jede check_*-Funktion laeuft in der reduzierten Version und muss bestehen; dazu Struktur
und Ausgabe von run_selftest, Fehlerbehandlung (Exception in einem Test -> weiter), und
dass selftest/cli pytest nicht importieren (selftest muss ohne pytest laufen, a-Shell).
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

from strategy_desk import selftest

REPO = Path(__file__).resolve().parent.parent


def _ascii(text: str) -> None:
    text.encode("ascii")


@pytest.mark.parametrize("number,fn", list(enumerate(selftest.CHECKS, start=1)),
                         ids=[f.__name__ for f in selftest.CHECKS])
def test_check_reduced_passes(number, fn):
    res = fn(full=False)
    assert isinstance(res, selftest.CheckResult)
    assert res.number == number and res.name
    _ascii(res.detail)
    assert res.passed, "%s: %s" % (res.name, res.detail)
    assert res.seconds >= 0.0
    assert "FEHLER" not in res.detail


def test_six_checks_in_spec_order():
    names = [f.__name__ for f in selftest.CHECKS]
    assert names == ["check_causality", "check_permutation", "check_accounting", "check_null",
                     "check_plant", "check_walkforward"]


def test_check_details_contain_numbers():
    assert "5 Templates" in selftest.check_causality().detail
    d = selftest.check_null().detail
    assert "40 Seeds x 99 Perm." in d and "<= 4 erlaubt" in d
    d = selftest.check_plant().detail
    assert "6 Seeds x 99 Perm." in d and ">= 5 verlangt" in d


def test_null_and_plant_parameters_statistically_sound():
    """Grenzen so, dass eine korrekte Implementierung nur mit ~1-2 % scheitert (Binomial-Schranke)."""
    from math import comb

    def tail(n, q, k):
        return sum(comb(n, i) * q ** i * (1 - q) ** (n - i) for i in range(k, n + 1))

    for (cases, n_perm, max_pos) in (selftest.NULL_RED, selftest.NULL_FULL):
        hits_max = int(selftest.NULL_ALPHA * (1 + n_perm) - 1e-9) - 1   # p < alpha <=> hits <= hits_max
        q = (1.0 + hits_max) / (1.0 + n_perm)
        assert q <= selftest.NULL_ALPHA
        assert 0.005 <= tail(len(cases), q, max_pos + 1) <= 0.025
        assert len(set(cases)) == len(cases)
    assert selftest.NULL_FULL[1] > selftest.NULL_RED[1] and len(selftest.NULL_FULL[0]) > len(selftest.NULL_RED[0])
    for (cases, n_perm, min_good) in (selftest.PLANT_RED, selftest.PLANT_FULL):
        assert min_good >= 0.8 * len(cases)
        # unter H0 waere "min_good von N mit p <= 0.02" praktisch unmoeglich
        assert tail(len(cases), selftest.PLANT_P, min_good) < 1e-6


def test_run_selftest_output_and_exit_code(monkeypatch):
    """run_selftest mit schnellen Ersatz-Checks: Zeilenformat, Zusammenfassung, Exit-Code, Fehler isoliert."""
    calls = []

    def ok(full=False, seed=selftest.SEED):
        calls.append(("ok", full, seed))
        return selftest.CheckResult(len(calls), "Gut", True, 0.25, "3 Pruefungen")

    @selftest._check(9, "Kaputt")
    def broken(full, seed):
        calls.append(("broken", full, seed))
        raise RuntimeError("Absicht ä")

    @selftest._check(8, "Falsch")
    def wrong(full, seed):
        selftest._need(False, "erste Abweichung t=3")
        return "nie"

    monkeypatch.setattr(selftest, "CHECKS", [ok, broken, ok, wrong, ok, ok])
    lines = []
    res = selftest.run_selftest(full=True, log=lines.append, seed=7)
    assert len(res.checks) == 6 and res.n_passed == 4
    assert not res.passed and res.exit_code == 1 and res.full
    assert all(c[1] is True and c[2] == 7 for c in calls)
    text = "\n".join(lines)
    _ascii(text)
    assert "[OK] 1 Gut (3 Pruefungen) 0.2 s" in text or "[OK] 1 Gut (3 Pruefungen) 0.3 s" in text
    assert "[FEHLT] 9 Kaputt (FEHLER: RuntimeError: Absicht ?)" in text
    assert "[FEHLT] 8 Falsch (erste Abweichung t=3)" in text
    assert selftest.FULL_HINT in text
    assert lines[-1].startswith("4/6 bestanden") and "FEHLGESCHLAGEN" in lines[-1]

    monkeypatch.setattr(selftest, "CHECKS", [ok] * 6)
    lines.clear()
    res = selftest.run_selftest(log=lines.append)
    assert res.passed and res.exit_code == 0
    assert lines[-1].startswith("6/6 bestanden") and "FEHLGESCHLAGEN" not in lines[-1]
    assert selftest.FULL_HINT not in "\n".join(lines)


def test_selftest_does_not_import_pytest():
    code = ("import sys; import strategy_desk.selftest, strategy_desk.cli; "
            "assert 'pytest' not in sys.modules, 'pytest importiert'")
    proc = subprocess.run([sys.executable, "-c", code], cwd=str(REPO), capture_output=True, timeout=60)
    assert proc.returncode == 0, proc.stderr


def test_selftest_source_has_no_pytest_net_or_file_writes():
    src = (REPO / "strategy_desk" / "selftest.py").read_text(encoding="utf-8")
    for bad in ("import pytest", "requests", "open(", "write_text", "to_csv", "ProcessPool"):
        assert bad not in src, bad


def test_subprocess_selftest_exit_0():
    """Echter Lauf `python -m strategy_desk selftest` (reduziert) mit Exit 0, Ausgabe ASCII."""
    proc = subprocess.run([sys.executable, "-m", "strategy_desk", "selftest"],
                          cwd=str(REPO), capture_output=True, timeout=600)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    text = proc.stdout.decode("ascii")
    assert text.count("[OK] ") == 6 and "[FEHLT]" not in text
    assert "6/6 bestanden" in text
    for n, name in enumerate(["Kausalitaet", "Permutations-Invarianten", "Buchhaltung", "Null-Test",
                              "Plant-Test", "Walk-forward"], start=1):
        assert "[OK] %d %s (" % (n, name) in text
