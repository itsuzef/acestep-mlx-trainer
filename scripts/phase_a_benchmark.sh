#!/bin/bash
# Run three fresh processes per backend and model, acquiring the GPU anew for each leg.
#
# Optional environment:
#   ACESTEP_GPU_RUN     command prefix each leg runs under (e.g. a GPU scheduler wrapper)
#   ACESTEP_GPU_OTHERS  shell command that prints one line per GPU job other than this
#                       benchmark's own leg, and nothing when there is none. It is sampled
#                       every two seconds into <leg>.gpu.log; isolated mode also waits for
#                       it to print nothing before each leg. Without it, occupancy is unknown.
set -euo pipefail
cd "$(dirname "$0")/.."
d="${ACESTEP_WORK_ROOT:?set ACESTEP_WORK_ROOT to the work directory (see README, Install)}"
export ACESTEP_WORK_ROOT="$d"
py="$d/env/upstream/bin/python"
others="${ACESTEP_GPU_OTHERS:-}"
tag=${1:?supply a fresh run tag}
[[ "$tag" =~ ^[a-zA-Z0-9_-]+$ ]] || exit 2
mode=${2:-shared}
[[ "$mode" == shared || "$mode" == isolated ]] || exit 2
if [[ "$mode" == isolated && -z "$others" ]]; then
  echo "ACESTEP_GPU_OTHERS is unset: isolation cannot be checked; occupancy will be unknown" >&2
fi
out="$d/logs/phase-a-$tag"
mkdir -p "$d/logs"
mkdir "$out"
for variant in base xl_base; do
  model=acestep-v15-${variant//_/-}
  data="$d/data/n2/n0-base"
  memory=14
  if [[ "$variant" == xl_base ]]; then
    data="$d/data/n4/xl"
    memory=40
  fi
  for repeat in 1 2 3; do
    order=(mps mlx)
    if [[ "$repeat" == 2 ]]; then order=(mlx mps); fi
    for backend in "${order[@]}"; do
      id="$variant-$backend-$repeat"
      if [[ "$mode" == isolated && -n "$others" ]]; then
        # Never start a leg while another workload is still using the GPU.
        # The per-leg log detects if a new workload enters once a leg begins.
        deadline=$((SECONDS + 2400))
        while [[ -n "$(/bin/bash -c "$others")" ]]; do
          if (( SECONDS >= deadline )); then
            echo "No isolated GPU window for $id within 40 minutes" >&2
            exit 75
          fi
          sleep 10
        done
      fi
      echo "$(date -u +%FT%TZ) start $id"
      if [[ "$backend" == mps ]]; then
        cmd=("$py" scripts/n0_run.py train "$variant" "phase-a-$tag-$repeat"
             --tensor-tag bf16-01 --precision fp32 --scheduler constant)
      else
        cmd=(/bin/bash scripts/n2_run.sh train "$d/models/$model" "$data"
             "$d/runs/phase-a/$model-$tag-$repeat" --epochs 3 --memory-gib "$memory")
      fi
      "${cmd[@]}" >"$out/$id.log" 2>&1 &
      child=$!
      trap 'kill "$child" 2>/dev/null || true; wait "$child" || true' EXIT
      while kill -0 "$child" 2>/dev/null; do
        if [[ -n "$others" ]]; then
          { date -u +%FT%TZ; /bin/bash -c "$others" || true; } >>"$out/$id.gpu.log"
        fi
        sleep 2
      done
      rc=0
      wait "$child" || rc=$?
      trap - EXIT
      echo "$(date -u +%FT%TZ) finish $id exit=$rc"
      printf '%s\t%s\n' "$id" "$rc" >>"$out/status.tsv"
      if (( rc != 0 )); then
        echo "Preserving failed leg and continuing to remaining cells" >&2
      fi
    done
  done
done
