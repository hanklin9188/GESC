#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
mode=${1:-local}
shift || true
export PY=${PY:-$HOME/miniconda3/envs/nanovllm/bin/python}
export PLOT_PY=${PLOT_PY:-$HOME/miniconda3/bin/python}
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4} TOKENIZERS_PARALLELISM=false MPLBACKEND=Agg
if [[ "$mode" == report ]]; then exec "$PLOT_PY" -m experiments.report "${1:-results/local}"; fi
cfg="configs/$mode.json"
[[ -f "$cfg" ]] || { echo "Unknown profile $mode"; exit 2; }
out=${GESC_OUT:-results/$mode}
mkdir -p "$out"
exec 9>"$out/.lock"
flock -n 9 || { echo "Run already active"; exit 1; }
exec > >(tee -a "$out/run.log") 2>&1
"$PLOT_PY" -c 'import matplotlib'
"$PY" -m unittest tests.test_core
if [[ "$mode" != smoke ]]; then
  if [[ -f ../URTC/artifacts/.llama-suite.lock ]]; then
    exec 8>../URTC/artifacts/.llama-suite.lock
    flock -n 8 || { echo "KVPareto is using the GPU"; exit 1; }
  fi
  exec 7>/tmp/gesc-"$UID".lock
  flock -n 7 || { echo "Another KVQuota run is active"; exit 1; }
  "$PY" -m unittest tests.test_gpu tests.flex
  if [[ ! -f "$out/profile.json" || "${GESC_PROFILE:-}" == 1 ]]; then "$PY" -m scripts.profile "$out"; fi
fi
"$PY" -u -m experiments.run "$cfg" "$out" "$@"
if [[ "$mode" == check ]]; then
  "$PY" -u -m scripts.quality_check "$out"
  "$PLOT_PY" -m experiments.report "$out"
fi
echo "Review: $(realpath "$out/index.html")"
