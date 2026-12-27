#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
p=${PAIR_ROOT:-../soft-prompt-compression}
if [[ ! -x "$p/v5.sh" && -x ../SpanFuse/v5.sh ]]; then p=../SpanFuse; fi
if [[ ! -x "$p/v5.sh" && -x ../PairPrompt/v5.sh ]]; then p=../PairPrompt; fi
[[ -x "$p/v5.sh" ]] || { echo "Set PAIR_ROOT to SpanFuse";exit 2; }
p=$(realpath "$p")
mode=${1:-full}
[[ $mode == quick || $mode == full ]] || exit 2
exec 7>"/tmp/two-v5-$UID.lock"
flock -n 7 || { echo "V5 already running";exit 1; }
root=$PWD
out=$root/results/v5/joint-$mode
mkdir -p "$out"
start=$SECONDS
deadline=$((SECONDS+6900))
failure=0
for dir in "$p" "$root"; do
  left=$((deadline-SECONDS))
  if ((left<=0)); then failure=1;break;fi
  echo "[$dir] $((left/60)) min left in compute budget"
  timeout -k 10 "$left" "$dir/v5.sh" "$mode" "${2:-}" || failure=1
done
if [[ ${2:-} == verify ]];then exit "$failure";fi
for pair in "SpanFuse:$p" "KVQuota:$root"; do
  name=${pair%%:*}
  dir=${pair#*:}
  src="$dir/results/v5/$mode"
  mkdir -p "$out/$name"
  if [[ -f "$src/manifest.json" ]] && timeout -k 5 45 "$dir/v5.sh" "$mode" report;then
    find "$src" -maxdepth 1 \( -name '*.csv' -o -name '*.svg' -o -name '*.tex' -o -name 'index.html' -o -name 'allocation.json' \) -exec cp {} "$out/$name/" \;
  else
    failure=1
    echo 'Report unavailable' >"$out/$name/index.html"
  fi
done
status="Finished"
if ((failure)); then status="Interrupted or failed. Partial records only. Inspect run.log and rerun.";fi
{
  echo "<meta charset=utf-8><style>body{font:16px system-ui;margin:4%}iframe{width:100%;height:850px;border:0}</style><h1>V5 / $mode</h1><p>$status · $((SECONDS-start)) seconds</p>"
  for name in SpanFuse KVQuota; do
    echo "<a href='$name/index.html'>$name</a><iframe src='$name/index.html'></iframe>"
  done
} >"$out/index.html"
echo "Review $out/index.html"
exit "$failure"
