#!/usr/bin/env bash
# Pre-registered runs (project/PREREGISTRATION.md incl. the 2026-12-02 23:04 amendment), in priority order, one GPU.
# Safe to restart at any time: finished runs are skipped, interrupted runs resume from runs/<name>/resume.pt.
# Installed as the user unit allo-queue.service (project/scripts/allo-queue.service).
set -u
cd "$(dirname "$0")/../.."
LOG=runs/overnight.log; mkdir -p runs
echo "$(date -Is) queue start at commit $(git rev-parse --short HEAD)" >> "$LOG"
# R_allo was launched by the first runner (pre-resume code); wait for it if it is still alive.
while pgrep -f "project.allo.train --name R_allo " >/dev/null; do sleep 30; done
T=(uv run python -m project.allo.train)
SEEDS5=(2607 5719 5390 1384 6484)
ENVS=(GridMaze-7 GridMaze-9 GridRoom-4 GridRoom-16 GridMaze-19)
EXT_A=($(seq -f "ext-%g" 0 20)); EXT_B=($(seq -f "ext-%g" 21 41))
run() {
  if [ -f "runs/$1/results.json" ]; then echo "$(date -Is) skip $1 (done)" >> "$LOG"; return; fi
  echo "$(date -Is) begin $1" >> "$LOG"; "${T[@]}" --name "$1" "${@:2}" >> "runs/$1.log" 2>&1; local rc=$?
  echo "$(date -Is) end $1 rc=$rc" >> "$LOG"
}
E=(--steps 20000 --n-samples 200000 --eval-every 2000 --seeds "${SEEDS5[@]}")
run R_allo      --algo allo --envs "${ENVS[@]}" --seeds "${SEEDS5[@]}"
run R_ggdo      --algo ggdo --envs "${ENVS[@]}" --seeds "${SEEDS5[@]}"
run A_noduals   --algo allo --lr-duals 0 --envs GridMaze-19 --seeds "${SEEDS5[@]}"
# R_perm_* and E_* run on Kaggle (project/kaggle/make_kernels.py, 2026-12-02 23:05). Wait up to 6 h for them, fetch,
# then run locally only what Kaggle did not deliver (fallback; e.g. a failed kernel).
project/kaggle/fetch.sh 21600
run R_perm_allo --algo allo --envs "${ENVS[@]}" --seeds "${SEEDS5[@]}" --permute-every 20000
run R_perm_ggdo --algo ggdo --envs "${ENVS[@]}" --seeds "${SEEDS5[@]}" --permute-every 20000
run E_allo_a    --algo allo --envs "${EXT_A[@]}" "${E[@]}"
run E_allo_b    --algo allo --envs "${EXT_B[@]}" "${E[@]}"
run E_ggdo_a    --algo ggdo --envs "${EXT_A[@]}" "${E[@]}"
run E_ggdo_b    --algo ggdo --envs "${EXT_B[@]}" "${E[@]}"
echo "$(date -Is) queue all done" >> "$LOG"
