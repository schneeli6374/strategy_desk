"""Live-Adapter - bewusst leere Schnittstelle (SPEC 0 und 9).

Echtgeld-Handel ist nicht Teil dieses Projekts: es gibt keine Order-Ausfuehrung,
keine Netzaufrufe und keine API-/Wallet-Keys. Jede Methode wirft
``LiveTradingNotSupported`` mit einer klaren Meldung. Die Paper-Engine
(paper.py) importiert dieses Modul nie.
"""

from __future__ import annotations

from typing import Any, NoReturn

LIVE_NOT_SUPPORTED_MESSAGE = (
    "Live-Ausfuehrung ist nicht Teil dieses Projekts (SPEC 0/9) - nur Paper-Trading."
)


class LiveTradingNotSupported(RuntimeError):
    """Wird von jeder Methode des Live-Adapters geworfen."""

    def __init__(self, message: str = LIVE_NOT_SUPPORTED_MESSAGE) -> None:
        super().__init__(message)


def _refuse() -> NoReturn:
    raise LiveTradingNotSupported(LIVE_NOT_SUPPORTED_MESSAGE)


class LiveAdapter:
    """Platzhalter fuer eine Boersen-Anbindung - jede Methode verweigert den Dienst."""

    def place_order(self, *args: Any, **kwargs: Any) -> NoReturn:
        """Order platzieren - nicht unterstuetzt."""
        _refuse()

    def cancel_order(self, *args: Any, **kwargs: Any) -> NoReturn:
        """Order stornieren - nicht unterstuetzt."""
        _refuse()

    def get_positions(self, *args: Any, **kwargs: Any) -> NoReturn:
        """Positionen abfragen - nicht unterstuetzt."""
        _refuse()

    def get_balance(self, *args: Any, **kwargs: Any) -> NoReturn:
        """Kontostand abfragen - nicht unterstuetzt."""
        _refuse()
