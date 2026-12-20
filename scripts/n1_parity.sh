#!/bin/bash
# Run the opt-in integration test against the pinned upstream checkout.
set -euo pipefail
cd "$(dirname "$0")/.."
d="${ACESTEP_WORK_ROOT:?set ACESTEP_WORK_ROOT to the work directory (see README, Install)}"
export ACESTEP_WORK_ROOT="$d"
up=$(cat "$d/sources/upstream-path")
headroom() { /usr/bin/memory_pressure -Q | awk '/free percentage:/ {gsub(/%/,"",$NF); print $NF}'; }
if [[ "${1:-}" != --locked ]]; then
  # Optional command prefix, e.g. a local GPU scheduler wrapper.
  exec ${ACESTEP_GPU_RUN:-} /bin/bash "$0" --locked "$@"
fi
shift
case "${1:-base}" in
  base) model=base; variant=base; minimum=50; budget=18 ;;
  xl_base) model=xl-base; variant=xl_base; minimum=65; budget=40 ;;
  *) exit 2 ;;
esac
if (( $# )); then shift; fi
[[ $(headroom) -ge $minimum ]] || { echo "Insufficient headroom (need $minimum%)"; exit 75; }
export PYTHONPATH="$PWD:$up" HF_HOME="$d/cache/hf" XDG_CACHE_HOME="$d/cache" TMPDIR="$d/cache/tmp"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 PYTORCH_ENABLE_MPS_FALLBACK=0 OMP_NUM_THREADS=1
"$d/env/upstream/bin/python" -u tests/n1_parity.py "$d/models/acestep-v15-$model" \
  "$d/data/n0/$variant-bf16-01/USUAN2300006.pt" --memory-gib "$budget" "$@" &
child=$!
trap 'kill "$child" 2>/dev/null || true; wait "$child" || true' EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
while kill -0 "$child" 2>/dev/null; do
  pct=$(headroom)
  if [[ "$pct" -lt 30 ]]; then
    echo "Parity host headroom guard stopped the test at ${pct}%"
    exit 75
  fi
  sleep 0.5
done
wait "$child"
trap - EXIT
