---
title: Modul ideas
tags: [strategy_desk, code]
---

# Modul ideas

Datei: `strategy_desk/ideas.py`

Ideen-Modul (SPEC §1, §13): das Sprachmodell schlaegt vor, die Engine rechnet.

Aufgabenteilung (SPEC §1): Das Sprachmodell liefert nur Vorschlaege - Template,
Parameterbereiche (Achsen), Symbole, einen Satz Edge und wer auf der Gegenseite
verliert. Es rechnet NIE Kennzahlen (Sharpe, PF, Return ...); Ideen mit solchen Feldern
werden verworfen. Jede Idee wird streng geprueft (``validate_idea``); Ideen ohne
konkreten Verlierer ("kein nennbarer Verlierer = kein Edge") oder mit unbekanntem
Template werden verworfen und mit Grund geloggt.

API:
  generate_ideas(n, cfg, session=None, log=None) -> IdeaSet
      mit ANTHROPIC_API_KEY: request_ideas (Anthropic-Messages-API per requests, kein
      SDK); ohne Key oder bei Fehlern: eingebaute Liste FALLBACK_IDEAS. Der Nachtlauf
      scheitert nie an den Ideen.
  request_ideas(n, cfg, session=None, sleep=time.sleep) -> List[dict]  (Rohideen)
  validate_idea(raw, idx, source="api") -> Idea   (wirft IdeaRejected(reason))
  idea_template(idea) -> strategies.Template      (nicht registriert, picklebar)
  format_ideas(ideaset) -> str (ASCII), save_ideas(cfg, ideaset) -> Path

Sicherheit: der API-Key wird nur aus der Umgebung gelesen, nur in den Request-Header
gelegt und nie gespeichert, geloggt oder in Fehlermeldungen ausgegeben.

## Oeffentliche Namen

- `IdeaRejected`
- `IdeasError`
- `Idea`
- `Rejected`
- `IdeaSet`
- `validate_idea`
- `schema`
- `build_prompt`
- `request_ideas`
- `generate_ideas`
- `idea_template`
- `format_ideas`
- `ideas_path`
- `save_ideas`

Related: [Modul-Uebersicht](INDEX.md), [Phasen-Uebersicht](../Phasen-Uebersicht.md)
