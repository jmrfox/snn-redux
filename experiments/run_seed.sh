#!/usr/bin/env bash
# Full Fashion-MNIST pipeline for one random seed. Usage: experiments/run_seed.sh <seed>
set -euo pipefail
cd "$(dirname "$0")/.."
seed=$1
export PYTHONUNBUFFERED=1
log=results/logs/seed${seed}.log
mkdir -p results/logs
{
  uv run python experiments/ptq.py --seed "$seed"
  uv run python experiments/state_usage.py --seed "$seed"
  uv run python experiments/qat.py --seed "$seed" --formats e2m1 e1m1 int4 int3 int2
  echo "SEED $seed DONE"
} > "$log" 2>&1 || { echo "SEED $seed FAILED (see $log)"; exit 1; }
echo "SEED $seed DONE"
