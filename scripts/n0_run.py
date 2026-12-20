"""Run the pinned upstream CLI with host memory guards and benchmark telemetry.

Set ACESTEP_GPU_RUN to a command prefix (for example a local GPU scheduler
wrapper) to run each job under it; by default the job runs directly.
"""
import argparse
import json
import logging
import math
import os
import re
import resource
import shlex
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

try:
    ROOT = Path(os.environ["ACESTEP_WORK_ROOT"]).resolve()
except KeyError:
    raise SystemExit("Set ACESTEP_WORK_ROOT to the work directory (see README, Install)") from None
GIB = 1 << 30
GPU_RUN = shlex.split(os.environ.get("ACESTEP_GPU_RUN", ""))


def emit(event, **kwargs):
    print(json.dumps(dict(event=event, **kwargs)), flush=True)


def free_percent():
    result = subprocess.check_output(["/usr/bin/memory_pressure", "-Q"], text=True, timeout=4)
    return int(re.search(r"free percentage: (\d+)%", result)[1])


def guard(args):
    initial = free_percent()
    if initial < 45:
        raise RuntimeError(f"Need 45% initial host headroom; observed {initial}%")
    # The machine supplies 128 GiB. Reserve 32 GiB plus substantial headroom
    # for host transients and CPU-side loading, independent of the MPS cap.
    total = int(subprocess.check_output(["/usr/sbin/sysctl", "-n", "hw.memsize"]))
    allowance = int(total * (initial - 34) / 100)
    env = dict(os.environ, N0_MPS_BUDGET=str(allowance))
    cmd = [sys.executable, "-u", __file__, "--inside-child", *sys.argv[2:]]
    emit("start", command=cmd, initial_free_percent=initial, mps_budget_bytes=allowance)
    start = time.monotonic()
    env["ACE_BENCH_START"] = str(start)
    child = subprocess.Popen(cmd, env=env)
    lowest = initial

    def stop(signum, _frame):
        raise InterruptedError(f"received {signum}")

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    try:
        while child.poll() is None:
            free = free_percent()
            lowest = min(lowest, free)
            if free < 30:
                raise RuntimeError(f"Host free-memory guard tripped at {free}%")
            if time.monotonic() - start > 6000:
                raise TimeoutError("Job exceeded its 100-minute GPU budget")
            time.sleep(0.5)
    finally:
        if child.poll() is None:
            child.terminate()
            try:
                child.wait(timeout=5)
            except subprocess.TimeoutExpired:
                child.kill()
                child.wait()
        emit("end", exit=child.returncode, min_host_free_percent=lowest,
             wall_s=round(time.monotonic() - start, 3))
    return child.returncode


def run(args):
    import torch

    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(name)s %(levelname)s %(message)s')
    if not torch.backends.mps.is_available():
        raise RuntimeError("Expected MPS, found unavailable")
    model = "acestep-v15-" + args.variant.replace("_", "-")
    data_root = ROOT / "data" / "n0"
    dataset = data_root / "dataset.json"
    count = 10
    for p in (ROOT / "models" / model / "config.json", dataset):
        if not p.is_file():
            raise RuntimeError(f"Missing input: {p}")
    tensor_dir = data_root / f"{args.variant}-{args.tensor_tag}"
    precision = args.precision
    # The pinned CLI validator/config reader lack XL aliases, although the
    # preprocessing and model loader recognize them. Use its documented literal path.
    cli_variant = model if args.stage == "train" and args.variant == "xl_base" else args.variant
    cli = [
        "--checkpoint-dir", str(ROOT / "models"), "--model-variant", cli_variant,
        "--device", "mps", "--precision", precision,
    ]
    if args.stage == "preprocess":
        tensor_dir.mkdir()
        cli += ["--preprocess", "--dataset-json", str(dataset),
                "--tensor-output", str(tensor_dir), "--max-duration", "60"]
    else:
        if len(list(tensor_dir.glob("*.pt"))) != count:
            raise RuntimeError(f"Expected {count} tensors in {tensor_dir}")
        output = ROOT / f"runs/n0/{args.variant}-{args.tag}"
        if output.exists():
            raise RuntimeError(f"Won't overwrite prior output at {output}")
        cli += [
            "--dataset-dir", str(tensor_dir), "--output-dir", str(output), "--yes",
            "--epochs", "3", "--save-every", "1", "--batch-size", "1",
            "--gradient-accumulation", "1", "--warmup-steps", "0", "--seed", "42",
            "--rank", "16", "--alpha", "32", "--dropout", "0",
            "--num-workers", "0", "--no-pin-memory", "--no-persistent-workers",
            "--log-every", "1", "--log-heavy-every", "1000",
        ]
    if args.stage == "train" and args.scheduler:
        cli += ["--scheduler-type", args.scheduler]
    recommended = torch.mps.recommended_max_memory()
    torch.mps.set_per_process_memory_fraction(min(1., int(os.environ["N0_MPS_BUDGET"]) / recommended))
    emit("config", torch=torch.__version__, recommended_mps_bytes=recommended,
         upstream_cli="python -m acestep.training_v2.cli.train_fixed", args=cli)

    stop_thread = threading.Event()
    peaks = {"allocated": 0, "driver": 0}

    def sample():
        peaks["allocated"] = max(peaks["allocated"], torch.mps.current_allocated_memory())
        peaks["driver"] = max(peaks["driver"], torch.mps.driver_allocated_memory())

    def collect():
        while not stop_thread.wait(0.1):
            sample()

    thread = threading.Thread(target=collect, daemon=True)
    thread.start()
    try:
        from acestep.training_v2.cli import train_fixed
        from acestep.training_v2.ui import progress
        # Instrument the iterator consumed by the upstream UI; no changes to
        # the training loop, loss, optimizer, or checkpoint code.
        original = progress.track_training
        epochs = []
        checkpoints = []

        def track(training_iter, **kw):
            def observe():
                for update in training_iter:
                    if update.kind == "fail":
                        raise RuntimeError(update.msg)
                    if update.kind == "epoch":
                        if not epochs:
                            emit("startup", seconds=time.monotonic()
                                 - float(os.environ["ACE_BENCH_START"]) - update.epoch_time,
                                 boundary="first epoch start, inferred from first epoch event")
                        epochs.append(update.step)
                    if update.kind == "checkpoint":
                        checkpoints.append(update.step)
                    if update.kind in {"step", "epoch", "checkpoint"}:
                        emit("update", kind=update.kind, step=update.step, loss=update.loss,
                             message=update.msg, epoch_time=update.epoch_time)
                        if not math.isfinite(update.loss):
                            raise RuntimeError("Non-finite upstream training loss")
                    yield update
            return original(training_iter=observe(), **kw)

        progress.track_training = track
        sys.argv = ["train_fixed", *cli]
        rc = train_fixed.main()
        if args.stage == "preprocess" and len(list(tensor_dir.glob("*.pt"))) != count:
            raise RuntimeError("Preprocessing did not yield the expected usable tensors")
        if args.stage == "train" and (epochs != [count, 2 * count, 3 * count] or checkpoints != epochs):
            raise RuntimeError(f"Incomplete training: epochs={epochs}, checkpoints={checkpoints}")
        return rc
    finally:
        stop_thread.set()
        thread.join()
        sample()
        emit("memory", peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
             peak_sampled_mps_allocated_bytes=peaks["allocated"],
             peak_sampled_mps_driver_bytes=peaks["driver"])


def main():
    script = str(Path(__file__).resolve())
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inside-lock", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--inside-child", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("stage", choices=["preprocess", "train"])
    parser.add_argument("variant", choices=["base", "xl_base"])
    parser.add_argument("tag", help="Unique run suffix for logs and artifacts")
    parser.add_argument("--tensor-tag", required=True)
    parser.add_argument("--precision", default="bf16", choices=["bf16", "fp32", "fp16"])
    parser.add_argument("--scheduler", choices=["cosine", "constant"])
    args = parser.parse_args()
    for tag in (args.tag, args.tensor_tag):
        if not re.fullmatch(r"[a-zA-Z0-9_-]+", tag):
            parser.error("run and tensor tags must be alphanumeric, underscore or dash")
    if args.inside_lock:
        return guard(args)
    if args.inside_child:
        return run(args)
    source = Path((ROOT / "sources/upstream-path").read_text().strip())
    temp = ROOT / "cache/tmp"
    temp.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, HF_HOME=str(ROOT / "cache/hf"), XDG_CACHE_HOME=str(ROOT / "cache"),
               TMPDIR=str(temp), HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
               PYTORCH_ENABLE_MPS_FALLBACK="0", PYTHONDONTWRITEBYTECODE="1",
               MPLCONFIGDIR=str(ROOT / "cache/matplotlib"))
    env["PYTHONPATH"] = str(source)
    cmd = [*GPU_RUN, sys.executable, "-u", script, "--inside-lock", *sys.argv[1:]]
    (ROOT / "logs").mkdir(exist_ok=True)
    log = ROOT / f"logs/n0-{args.stage}-{args.variant}-{args.tag}.log"
    print(log, flush=True)
    with log.open("x") as stream:
        stream.write(json.dumps(dict(event="launch", cwd=str(ROOT), upstream_source=str(source), command=cmd)) + "\n")
        stream.flush()
        return subprocess.call(cmd, cwd=ROOT, env=env, stdout=stream, stderr=stream)


if __name__ == "__main__":
    sys.exit(main())
