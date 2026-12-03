---
title: Modul scheduler
tags: [strategy_desk, code]
---

# Modul scheduler

Datei: `strategy_desk/scheduler.py`

Scheduler-Hilfe fuer den Nachtlauf (SPEC 8).

Erzeugt nur TEXT: die schtasks-Befehle fuer den Windows Task Scheduler, eine
cron-Zeile und eine Hilfeseite inkl. Hinweisen fuer a-Shell (iPad). Es wird
hier NIE schtasks oder crontab ausgefuehrt - der Nutzer kopiert die Befehle
selbst. Pfade mit Leerzeichen werden korrekt gequotet.

## Oeffentliche Namen

- `windows_commands`
- `cron_line`
- `format_scheduler_help`
- `paper_windows_commands`
- `paper_cron_line`
- `format_paper_scheduler_help`
- `recheck_windows_commands`
- `recheck_cron_line`
- `format_recheck_scheduler_help`

Related: [Modul-Uebersicht](INDEX.md), [Phasen-Uebersicht](../Phasen-Uebersicht.md)
