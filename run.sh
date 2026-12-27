#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
root=$PWD
export DATA=${DATA:-$HOME/.cache/huggingface/datasets/wikitext/wikitext-2-raw-v1/0.0.0/4c6a41deac4b4d5d}
if [[ ${1:-all} =~ ^(all|pilot|check)$ ]]; then
  export PHASE2_RUN=${PHASE2_RUN:-$root/../URTC/artifacts/phase2-full}
  if [[ -z ${GESC_OUT:-} || $GESC_OUT == "$root/results/v2-all" ]]; then
    export GESC_OUT="$root/results/llama-${1:-all}"
  fi
fi
mode=${1:-all}
shift || true
if [[ $mode == v1 ]]; then exec bash ./run-v1.sh "$@"; fi
export PY=${PY:-$HOME/miniconda3/envs/nanovllm/bin/python}
export PLOT_PY=${PLOT_PY:-$HOME/miniconda3/bin/python}
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4} MPLBACKEND=Agg TOKENIZERS_PARALLELISM=false
export PYTHONPATH="$root/v2${PYTHONPATH:+:$PYTHONPATH}"
if [[ $mode == report ]];then
  dest=$(realpath "${1:-results/llama-all}")
  cd v2
  exec "$PLOT_PY" -m bench.report "$dest"
fi
out=$(realpath -m "${GESC_OUT:-results/v2-$mode}")
mkdir -p "$out"
cd v2
cfg="configs/$mode.json"
[[ -f "$cfg" || "$mode" == verify ]] || { echo 'Choose verify, check, all, or a config name'; exit 2; }
exec 9>"$out/.lock"
flock -n 9 || { echo "Run already active"; exit 1; }
exec > >(tee -a "$out/run.log") 2>&1
mkdir -p build
g++ -std=c++17 -O3 -fopenmp -fPIC -shared gesc/exact.cpp -o "build/exact.$$.so"
mv "build/exact.$$.so" build/exact.so
"$PY" scripts/verify_gesc.py |tee "$out/appendix.txt"
"$PY" -m unittest -v tests.test_v2.TestMath
if [[ "$mode" == verify ]];then exit 0;fi
"$PLOT_PY" -c "import matplotlib, numpy"
exec 8>"/tmp/gesc-$UID.lock"
flock -n 8 || { echo 'GPU in use by KVQuota'; exit 1; }
if [[ -f "$root/../URTC/artifacts/.llama-suite.lock" ]];then
  exec 7>"$root/../URTC/artifacts/.llama-suite.lock"
  flock -n 7 || { echo 'KVPareto running'; exit 1; }
fi
"$PY" -m unittest -v tests.test_v2.TestGpu
model=$("$PY" -c 'import json,sys,os;print(os.path.expanduser(json.load(open(sys.argv[1]))["model"]))' "$cfg")
if [[ $model == *Qwen3-0.6B* && -d "${NANO_PATH:-$root/../nano-vllm}/nanovllm" ]]; then
  TORCHDYNAMO_DISABLE=1 "$PY" -m scripts.nano_check "$model" "$out/nano.json"
fi
if [[ "$mode" == all && ( ! -f "$out/profile.json" || "${GESC_PROFILE:-}" == 1 ) ]];then
  "$PY" -m scripts.profile "$out"
fi
echo "Report: $out/index.html"
"$PY" -u -m bench.runner "$cfg" "$out"
if [[ "$mode" == all || "$mode" == pilot ]];then
  "$PY" -u -m scripts.controls "$out"
  "$PLOT_PY" -m bench.report "$out"
fi
echo "Review: $out/index.html"
