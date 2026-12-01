"""HTTP-Helfer mit Retries und Rate-Limit-Pausen (SPEC §2).

Fehlermeldungen enthalten immer URL und HTTP-Status. Die Session ist injizierbar,
damit Tests mit Fake-Antworten offline laufen (SPEC §11).
"""
from __future__ import annotations

import time
from typing import Any, Callable, Optional

from .config import NetConfig

RETRY_STATUS = {418, 429, 500, 502, 503, 504}


class DataError(RuntimeError):
    """Daten fehlen oder sind unbrauchbar -> klar abbrechen, nie Zahlen erfinden."""


class HttpError(DataError):
    def __init__(self, url: str, status: Optional[int], detail: str = ""):
        self.url = url
        self.status = status
        msg = "HTTP-Fehler: URL %s, HTTP-Status %s" % (url, status if status is not None else "keine Antwort")
        if detail:
            msg += " - " + detail[:300]
        super().__init__(msg)


def default_session():
    import requests

    s = requests.Session()
    s.headers["User-Agent"] = "strategy_desk/0.1"
    return s


def request_json(
    method: str,
    url: str,
    *,
    params: Optional[dict] = None,
    json: Any = None,
    session=None,
    net: Optional[NetConfig] = None,
    sleep: Callable[[float], None] = time.sleep,
) -> Any:
    """GET/POST mit Retries. Gibt geparstes JSON zurueck oder wirft HttpError."""
    net = net or NetConfig()
    session = session or default_session()
    method = method.upper()
    last_status: Optional[int] = None
    last_detail = ""
    for attempt in range(net.retries + 1):
        try:
            if method == "GET":
                resp = session.get(url, params=params, timeout=net.timeout)
            else:
                resp = session.post(url, json=json, timeout=net.timeout)
        except Exception as exc:  # Verbindungsfehler, Timeout
            last_status, last_detail = None, "%s: %s" % (type(exc).__name__, exc)
        else:
            status = int(resp.status_code)
            if 200 <= status < 300:
                try:
                    return resp.json()
                except Exception as exc:
                    raise HttpError(url, status, "Antwort ist kein JSON (%s)" % exc)
            last_status = status
            last_detail = str(getattr(resp, "text", "") or "")
            if status not in RETRY_STATUS:
                raise HttpError(url, status, last_detail)
            retry_after = None
            headers = getattr(resp, "headers", None) or {}
            try:
                retry_after = float(headers.get("Retry-After")) if headers.get("Retry-After") else None
            except (TypeError, ValueError):
                retry_after = None
            if attempt < net.retries:
                sleep(retry_after if retry_after is not None else net.retry_pause * (2 ** attempt))
                continue
            break
        if attempt < net.retries:
            sleep(net.retry_pause * (2 ** attempt))
    raise HttpError(url, last_status, "nach %d Versuchen: %s" % (net.retries + 1, last_detail))
