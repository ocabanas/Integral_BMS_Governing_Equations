#!/usr/bin/env bash
# Launch the two-step Lorenz MCMC for the three datasets (SNR 40, 30, 20), 3 runs each.
#
#   paper/launch_lorentz.sh [first_run]
#
# One MCMC per noise level at a time: the three noise levels run in parallel (3 processes), and each noise level runs
# its 3 runs one after the other (run n+1 starts when run n of the same noise has finished).
# Runs are named Lorentz_SNR_<snr>_run_<n> (n = first_run .. first_run+2) and each has its own log in Examples/logs/.
# Only the dataset and the experiment name are passed to run_mcmc_lorentz.py; the number of steps is set in that script.
# A run refuses to start if its experiment name already has outputs (the chain then goes on with the next run),
# so pass first_run=4 to launch a fresh batch.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY="$ROOT/.venv/bin/python"
LOGS="$ROOT/Examples/logs"
FIRST="${1:-1}"
mkdir -p "$LOGS"
cd "$ROOT"

# the 3 runs of one noise level, one after the other
chain='
snr=$1; first=$2; py=$3; logs=$4
for run in $(seq "$first" $((first + 2))); do
    exp="Lorentz_SNR_${snr}_run_${run}"
    "$py" -u paper/run_mcmc_lorentz.py "lorentz_SNR_${snr}_0.csv" "$exp" >> "$logs/${exp}.log" 2>&1 \
        || echo "$(date "+%F %T") $exp exited with an error (see its log)" >> "$logs/Lorentz_SNR_${snr}_chain.log"
done
'

for snr in 40 30 20; do
    nohup bash -c "$chain" _ "$snr" "$FIRST" "$PY" "$LOGS" > /dev/null 2>&1 &
    echo "started the chain of SNR $snr: runs $FIRST..$((FIRST + 2)) one after the other (pid $!)"
done

echo "3 chains running. Follow with: tail -f paper/logs/Lorentz_SNR_*_run_*.log"
