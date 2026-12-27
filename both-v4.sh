#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
p=${PAIR_ROOT:-../soft-prompt-compression}
if [[ ! -x "$p/v4.sh" && -x ../SpanFuse/v4.sh ]];then p=../SpanFuse; fi
if [[ ! -x "$p/v4.sh" && -x ../PairPrompt/v4.sh ]]; then p=../PairPrompt; fi
[[ -x "$p/v4.sh" ]] || { echo "Set PAIR_ROOT to the SpanFuse checkout";exit 2; }
mode=${1:-full}
[[ $mode == full || $mode == quick ]] || exit 2
exec 7>"/tmp/two-v4-$UID.lock"
flock -n 7 || { echo "Already running";exit 1; }
./v4.sh "$mode" verify
"$p/v4.sh" "$mode" verify
if [[ ${2:-} == verify ]];then exit;fi
failed=()
"$p/v4.sh" "$mode" prepared || failed+=(SpanFuse)
./v4.sh "$mode" prepared || failed+=(KVQuota)
python3 v4/review.py "$mode" "$p" "${failed[@]}"
(( ${#failed[@]} == 0 ))
