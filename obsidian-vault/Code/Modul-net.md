---
title: Modul net
tags: [strategy_desk, code]
---

# Modul net

Datei: `strategy_desk/net.py`

HTTP-Helfer mit Retries und Rate-Limit-Pausen (SPEC §2).

Fehlermeldungen enthalten immer URL und HTTP-Status. Die Session ist injizierbar,
damit Tests mit Fake-Antworten offline laufen (SPEC §11).

## Oeffentliche Namen

- `DataError`
- `HttpError`
- `default_session`
- `request_json`

Related: [Modul-Uebersicht](INDEX.md), [Phasen-Uebersicht](../Phasen-Uebersicht.md)
