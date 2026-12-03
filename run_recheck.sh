#!/bin/sh
# Re-Check-Wrapper fuer cron (Linux/macOS) und a-Shell (iPad).
# POSIX-sh: kein bash-only Syntax (kein [[ ]], keine Arrays, kein pipefail).
#
# Aufruf:  sh run_recheck.sh [Optionen fuer "recheck"]
#   z. B.  sh run_recheck.sh --root /pfad/zum/desk
# Python-Befehl ueberschreibbar:  STRATEGY_DESK_PYTHON=/usr/bin/python3 sh run_recheck.sh
# Ausgabe (stdout+stderr) wird an logs/recheck_<YYYY-MM-DD>.log angehaengt,
# der Exit-Code des Python-Aufrufs wird durchgereicht.
set -u

dir=$(cd "$(dirname "$0")" && pwd) || exit 1
cd "$dir" || exit 1
mkdir -p logs || exit 1

py=${STRATEGY_DESK_PYTHON:-python3}
log="logs/recheck_$(date +%Y-%m-%d).log"

echo "===== START $(date '+%Y-%m-%d %H:%M:%S') | $py -m strategy_desk recheck $* =====" >>"$log"
# Direkt umleiten (keine Pipe nach tee), damit $? der Exit-Code von Python ist.
"$py" -m strategy_desk recheck "$@" >>"$log" 2>&1
rc=$?
echo "===== ENDE  $(date '+%Y-%m-%d %H:%M:%S') | Exit-Code $rc =====" >>"$log"
echo "" >>"$log"

echo "Re-Check beendet (Exit-Code $rc), Log: $dir/$log"
exit "$rc"
