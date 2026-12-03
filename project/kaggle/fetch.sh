#!/usr/bin/env bash
# Wait for the Kaggle kernels (project/kaggle/make_kernels.py) to finish, download their output, and move each finished
# run into runs/<name>/ unless a local copy already has results.json or is being trained right now.
#   [KERNELS="allo-ablation"] project/kaggle/fetch.sh [max_wait_seconds]      (default 0 = check once)
set -u
cd "$(dirname "$0")/../.."
set -a; . ./.env; set +a
K=(uvx --with six --from kaggle kaggle)
LOG=runs/overnight.log; MAXW=${1:-0}; T0=$(date +%s)
for k in ${KERNELS:-allo-r-perm allo-extension}; do
  while :; do
    st=$("${K[@]}" kernels status "shkarupylomaxim/$k" 2>&1 | tail -1)
    case "$st" in *COMPLETE*|*ERROR*|*CANCEL*) break;; esac
    (( $(date +%s) - T0 >= MAXW )) && { echo "$(date -Is) kaggle $k not done: $st" >> "$LOG"; continue 2; }
    sleep 120
  done
  echo "$(date -Is) kaggle $k: $st" >> "$LOG"
  out=runs/kaggle_out/$k; mkdir -p "$out"
  [ -d "$out/runs" ] || "${K[@]}" kernels output "shkarupylomaxim/$k" -p "$out" >> "$LOG" 2>&1
  for d in "$out"/runs/*/; do
    n=$(basename "$d")
    if [ -f "$d/results.json" ] && [ ! -f "runs/$n/results.json" ] && ! pgrep -f "project.allo.train --name $n " >/dev/null; then
      rm -rf "runs/$n"; cp -r "$d" "runs/$n"; echo "kaggle (T4)" > "runs/$n/WHERE"
      echo "$(date -Is) fetched $n from kaggle $k" >> "$LOG"
    fi
  done
done
