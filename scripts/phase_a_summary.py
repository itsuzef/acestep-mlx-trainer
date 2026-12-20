"""Extract Phase A benchmark receipts without mixing co-load conditions."""

import argparse
import json
from pathlib import Path
import re


def events(text):
    return [json.loads(line) for line in text.splitlines() if line.startswith("{")]


def summarize(root, tag, leg):
    variant, backend, repeat = leg.split("-")
    batch = root / f"phase-a-{tag}"
    # Each sample is a timestamp line followed by one line per other GPU job.
    slots = batch / f"{leg}.gpu.log"
    samples = re.split(r"(?m)^\d{4}-\d\d-\d\dT[^\n]*\n", slots.read_text())[1:] \
        if slots.is_file() else []
    shared = any(sample.strip() for sample in samples)
    row = dict(model=variant, backend=backend, repeat=int(repeat),
               occupancy="shared" if shared else "no overlap sampled" if samples else "unknown")
    if backend == "mps":
        data = events((root / f"n0-train-{variant}-phase-a-{tag}-{repeat}.log").read_text())
        epochs = [r["epoch_time"] for r in data if r.get("kind") == "epoch"]
        row["startup_s"] = next((r["seconds"] for r in data if r.get("event") == "startup"), None)
        row["wall_s"] = next(r["wall_s"] for r in data if r.get("event") == "end")
        row.update({k: v for r in data if r.get("event") == "memory"
                    for k, v in r.items() if k.endswith("_bytes")})
    else:
        log = (batch / f"{leg}.log").read_text()
        data = events(log)
        epochs = [r["seconds"] for r in data if "epoch" in r]
        row["startup_s"] = next((r["startup_seconds"] for r in data if "startup_seconds" in r), None)
        row["wall_s"] = float(re.search(r"([0-9.]+) real", log)[1])
        row["peak_rss_bytes"] = int(re.search(r"(\d+)\s+maximum resident", log)[1])
        row["peak_mlx_bytes"] = max(r["peak_mlx_bytes"] for r in data if "epoch" in r)
    if len(epochs) != 3 or min(epochs) <= 0:
        raise ValueError(f"Incomplete epoch telemetry for {leg}: {epochs}")
    return row | {"epoch_s": epochs, "steps_per_s": 30 / sum(epochs)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("logs", type=Path)
    parser.add_argument("tag")
    args = parser.parse_args()
    batch = args.logs / f"phase-a-{args.tag}"
    for line in (batch / "status.tsv").read_text().splitlines():
        leg, code = line.split()
        result = summarize(args.logs, args.tag, leg) if code == "0" else {"leg": leg, "exit": int(code)}
        print(json.dumps(result))


if __name__ == "__main__":
    main()
