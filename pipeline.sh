#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export GESC=$PWD
export KVROOT=${KVROOT:-$(realpath ../URTC)}
export JOINT=${JOINT:-$GESC/results/joint}
export PHASE2_RUN=${PHASE2_RUN:-$KVROOT/artifacts/phase2-full}
export GESC_OUT=${GESC_OUT:-$GESC/results/llama-all}
mkdir -p "$JOINT"
exec 6>"$JOINT/pipeline.lock"
flock -n 6 || { echo "Pipeline already running"; exit 1; }
exec > >(tee -a "$JOINT/pipeline.log") 2>&1
stage=start
status(){ printf '%s %s %s\n' "$(date -Is)" "$stage" "$1" | tee "$JOINT/status.txt"; }
trap 'rc=$?; if ((rc!=0)); then status "stopped (exit $rc)"; fi' EXIT
if [[ ${1:-} != --joint-only ]]; then
  stage=1-KVPareto; status running
  (cd "$KVROOT" && bash phase2.sh --lean)
  status completed
  stage=2-GESC; status running
  (cd "$GESC" && ./run.sh all)
  status completed
fi
stage=3-Joint; status running
bash "$GESC/joint/run.sh"
status completed
