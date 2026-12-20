#!/bin/bash
# Prepare the same frozen public sources with model-specific preprocessing.
set -euo pipefail
cd "$(dirname "$0")/.."
root="${ACESTEP_WORK_ROOT:?set ACESTEP_WORK_ROOT to the work directory (see README, Install)}"
export ACESTEP_WORK_ROOT="$root"
py="$root/env/upstream/bin/python"
case "${1:-}" in
  sources)
    "$py" scripts/n0_dataset.py
    "$py" scripts/kit_public_fixture.py docs/n0-audio-manifest.json "$root/data/n0"
    ;;
  base|xl_base)
    variant=$1
    "$py" scripts/kit_public_fixture.py docs/n0-audio-manifest.json "$root/data/n0"
    "$py" scripts/n0_run.py preprocess "$variant" 01 --tensor-tag bf16-01
    dest="$root/data/n2/n0-base"
    [[ "$variant" != xl_base ]] || dest="$root/data/n4/xl"
    "$py" scripts/n2_export_tensors.py "$root/data/n0/$variant-bf16-01" "$dest"
    ;;
  *) echo "usage: bash scripts/kit_prepare.sh {sources|base|xl_base}" >&2; exit 2 ;;
esac
