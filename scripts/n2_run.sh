#!/bin/bash
# Run the MLX trainer (PyTorch imports blocked) or the adapter round trip with host guards.
set -euo pipefail
cd "$(dirname "$0")/.."
d="${ACESTEP_WORK_ROOT:?set ACESTEP_WORK_ROOT to the work directory (see README, Install)}"
export ACESTEP_WORK_ROOT="$d"
up=$(cat "$d/sources/upstream-path")
py="$d/env/upstream/bin/python"
export PYTHONPATH="$PWD:$up" HF_HOME="$d/cache/hf" XDG_CACHE_HOME="$d/cache" TMPDIR="$d/cache/tmp"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 PYTORCH_ENABLE_MPS_FALLBACK=0 OMP_NUM_THREADS=1
headroom() { /usr/bin/memory_pressure -Q | awk '/free percentage:/ {gsub(/%/,"",$NF); print $NF}'; }
if [[ "${1:-}" != --locked ]]; then
  # Optional command prefix, e.g. a local GPU scheduler wrapper.
  exec ${ACESTEP_GPU_RUN:-} /bin/bash "$0" --locked "$@"
fi
shift
[[ $(headroom) -ge 44 ]] || { echo "Insufficient initial host headroom (need 44%)"; exit 75; }
stage=$1
shift
case "$stage" in
  train)
    if [[ "$*" == *acestep-v15-xl-base* ]]; then
      [[ $(headroom) -ge 55 ]] || { echo "XL training needs 55% initial host headroom"; exit 75; }
    fi
    cmd=("$py" -u -c 'import os,runpy,sys,time; os.environ["ACE_BENCH_START"] = str(time.monotonic()); sys.modules["torch"] = None; runpy.run_module("acestep_mlx.train",run_name="__main__")' "$@");;
  verify)
    if [[ "${1:-}" == */acestep-v15-xl-base ]]; then
      [[ $(headroom) -ge 60 ]] || { echo "XL round trip needs 60% initial host headroom"; exit 75; }
    fi
    cmd=("$py" -u tests/n2_roundtrip.py "$@");;
  *) echo "Unknown stage: $stage" >&2; exit 2;;
esac
printf 'Running:'; printf ' %q' "${cmd[@]}"; printf '\n'
/usr/bin/time -l "${cmd[@]}" &
child=$!
trap 'kill "$child" 2>/dev/null || true; wait "$child" || true' EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
while kill -0 "$child" 2>/dev/null; do
  pct=$(headroom)
  if [[ "$pct" -lt 30 ]]; then
    echo "Host headroom guard stopped the job at ${pct}%"
    pkill -TERM -P "$child" || true
    exit 75
  fi
  if (( SECONDS > 6000 )); then
    echo "Job exceeded its 100-minute GPU budget"
    pkill -TERM -P "$child" || true
    exit 75
  fi
  sleep 0.5
done
wait "$child"
trap - EXIT
