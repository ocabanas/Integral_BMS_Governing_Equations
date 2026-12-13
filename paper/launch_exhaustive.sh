#!/usr/bin/env bash
# Launch the three exhaustive searches (SNR 40, 30, 20) one after the other, in the background.
#
#   paper/launch_exhaustive.sh [nmax] [workers]
#
# A single background chain: SNR 40 first, then SNR 30 when it has finished, then SNR 20 (workers = processes of the
# running search, default 5; nmax = max terms per equation, default 3).
# Each search gets its own log in Examples/logs/. Searches checkpoint and resume: if the chain is stopped, re-run this
# script and every search continues where it left off (finished ones just report their result and exit).
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY="$ROOT/.venv95/bin/python"
[ -x "$PY" ] || PY="$ROOT/.venv/bin/python"      # fall back to the default environment
LOGS="$ROOT/Examples/logs"
NMAX="${1:-3}"
WORKERS="${2:-5}"
mkdir -p "$LOGS"
cd "$ROOT"

# the three searches, one after the other
chain='
py=$1; logs=$2; nmax=$3; workers=$4
for snr in 40 30 20; do
    exp="Lorentz_SNR_${snr}"      # the search appends _exh_top.csv, _exh_best.pkl, _exh_progress.pkl
    "$py" -u paper/exhaustive_search.py "lorentz_SNR_${snr}_0.csv" "$exp" "$nmax" "$workers" \
        >> "$logs/${exp}_exh.log" 2>&1 \
        || echo "$(date "+%F %T") $exp exited with an error (see its log)" >> "$logs/Lorentz_exh_chain.log"
done
'

nohup bash -c "$chain" _ "$PY" "$LOGS" "$NMAX" "$WORKERS" > /dev/null 2>&1 &
echo "started the exhaustive searches SNR 40 -> 30 -> 20 one after the other (pid $!, nmax=$NMAX, $WORKERS workers)"
echo "Follow with: tail -f Examples/logs/Lorentz_SNR_*_exh.log"
