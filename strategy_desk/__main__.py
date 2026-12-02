"""Einstieg: python -m strategy_desk <befehl> (SPEC §10).

Der Guard macht das Modul Windows-spawn-sicher: Kindprozesse von
multiprocessing importieren __main__ erneut, starten die CLI aber nicht.
"""
from __future__ import annotations

from .cli import main

if __name__ == "__main__":
    raise SystemExit(main())
