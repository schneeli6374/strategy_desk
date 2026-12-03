@echo off
rem Paper-Tick-Wrapper fuer den Windows Task Scheduler (schtasks).
rem Aufruf:  run_paper_tick.bat [Optionen fuer "paper-tick"]
rem   z. B.  run_paper_tick.bat --root C:\desk
rem Python-Befehl ueberschreibbar per Umgebungsvariable STRATEGY_DESK_PYTHON
rem   (Pfad zu python.exe, Leerzeichen erlaubt; Standard: python).
rem Ausgabe (stdout+stderr) wird an logs\paper_tick_<YYYY-MM-DD>.log angehaengt,
rem der Exit-Code des Python-Aufrufs wird durchgereicht.
setlocal
cd /d "%~dp0"
if not exist "logs" mkdir "logs"

set "PY=python"
if defined STRATEGY_DESK_PYTHON set "PY=%STRATEGY_DESK_PYTHON:"=%"

rem Datum unabhaengig von der Laenderkennung (%DATE% ist lokalisiert)
set "TODAY="
for /f "usebackq delims=" %%i in (`""%PY%" -c "import datetime; print(datetime.date.today().isoformat())""`) do set "TODAY=%%i"
if not defined TODAY set "TODAY=unbekannt"
set "LOG=logs\paper_tick_%TODAY%.log"

>>"%LOG%" echo ===== START %DATE% %TIME% ^| %PY% -m strategy_desk paper-tick %* =====
"%PY%" -m strategy_desk paper-tick %* >>"%LOG%" 2>&1
set "RC=%ERRORLEVEL%"
>>"%LOG%" echo ===== ENDE  %DATE% %TIME% ^| Exit-Code %RC% =====
>>"%LOG%" echo.

echo Paper-Tick beendet (Exit-Code %RC%), Log: %CD%\%LOG%
endlocal & exit /b %RC%
