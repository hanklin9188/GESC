#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export GESC=$PWD KVROOT=${KVROOT:-$(realpath ../URTC)}
export OUT=${PHASE2_RUN:-$KVROOT/artifacts/phase2-full} JOINT=${JOINT:-$GESC/results/joint}
export LLAMA_GESC=${GESC_OUT:-$GESC/results/llama-all}
if [[ $LLAMA_GESC == "$GESC/results/v2-all" ]]; then export LLAMA_GESC="$GESC/results/llama-all"; fi
export PYTHONPATH="$GESC/v2:$KVROOT/experiments/transformer_pareto:$KVROOT/experiments/recoverable_kv:$KVROOT:$GESC"
export OMP_NUM_THREADS=4 HF_HUB_OFFLINE=1 MPLBACKEND=Agg TOKENIZERS_PARALLELISM=false
export PLOT_PY=${PLOT_PY:-$HOME/miniconda3/bin/python}
PY=${PY:-$HOME/miniconda3/envs/nanovllm/bin/python}
mkdir -p "$JOINT/raw"
cd v2
if [[ ${1:-} == report ]]; then exec "$PLOT_PY" -m joint.report; fi
if [[ ${1:-} == check ]]; then exec "$PY" -m joint.check; fi
exec 8>"/tmp/gesc-$UID.lock"
exec 7>"$KVROOT/artifacts/.llama-suite.lock"
flock -n 8 && flock -n 7 || exit 1
"$PY" -u -m joint.study
