#!/usr/bin/env bash
# One-shot supervisor for a pipeline launched before the Llama migration.
set -euo pipefail
cd "$(dirname "$0")/.."
dir=results/joint
flock "$dir/pipeline.lock" true
if grep -q '2-GESC completed' "$dir/pipeline.log" && ! grep -q '3-Joint running' "$dir/pipeline.log"; then
  exec ./pipeline.sh --joint-only
fi
