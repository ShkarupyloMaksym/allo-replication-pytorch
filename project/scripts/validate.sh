#!/usr/bin/env bash
# Pre-registered validation runs V (PREREGISTRATION.md, 2026-12-03): GridRoom-4, 5 seeds, RTX 4050, 5 arms launched in parallel.
set -u
cd "$(dirname "$0")/../.."
S=(--envs GridRoom-4 --seeds 2607 5719 5390 1384 6484)
T=(uv run python -m project.allo.train)
run() { [ -f "runs/$1/results.json" ] && return 0; "${T[@]}" --name "$1" "${@:2}" >> "runs/$1.log" 2>&1; }
run V_ggdo_perm --algo ggdo "${S[@]}" --permute-every 20000 --init legacy &
run V_ggdo      --algo ggdo "${S[@]}" --init legacy &
run V_ggdo_fix  --algo ggdo "${S[@]}" --init per-layer &
run V_allo      --algo allo "${S[@]}" --init legacy &
run V_allo_fix  --algo allo "${S[@]}" --init per-layer &
wait
echo "$(date -Is) validate done" >> runs/overnight.log
