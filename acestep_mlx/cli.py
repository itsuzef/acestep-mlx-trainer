"""Install pinned trainer assets and run the existing preprocessing and MLX trainer."""
import argparse
from contextlib import contextmanager
from pathlib import Path
import os
import platform
import shutil
import subprocess
import sys
import tarfile
import tempfile
from urllib.request import urlopen


UPSTREAM_REV = "ca1e85fe9430179831e6bc6be790c332190a3866"
UPSTREAM_DIR = f"ACE-Step-1.5-{UPSTREAM_REV}"
UPSTREAM_URL = f"https://codeload.github.com/ace-step/ACE-Step-1.5/tar.gz/{UPSTREAM_REV}"
MODELS = {
    "base": ("acestep-v15-base", "e432212fec32b8965a14ffa57ae653438d6abd14",
             ("model.safetensors", "modeling_acestep_v15_base.py")),
    "xl_base": ("acestep-v15-xl-base", "220c1166efbdd9583eafcb12eb160594bbfcb241",
                ("model.safetensors.index.json", "modeling_acestep_v15_xl_base.py",
                 *(f"model-{i:05d}-of-00004.safetensors" for i in range(1, 5)))),
}
SHARED_REV = "19671f406d603126926c1b7e2adc169acbcade22"
SHARED_FILES = ("vae/config.json", "vae/diffusion_pytorch_model.safetensors",
                *(f"Qwen3-Embedding-0.6B/{name}" for name in (
                    "added_tokens.json", "chat_template.jinja", "config.json", "merges.txt",
                    "model.safetensors", "special_tokens_map.json", "tokenizer.json",
                    "tokenizer_config.json", "vocab.json")))


def check_platform():
    if platform.system() != "Darwin" or platform.machine() != "arm64":
        raise ValueError("An Apple Silicon Mac and an arm64 Python are required")
    if int(platform.mac_ver()[0].split(".")[0]) < 26:
        raise ValueError("The pinned MLX wheels require macOS 26 or newer")


def require_program(name):
    path = shutil.which(name)
    if path is None:
        raise ValueError(f"{name} is required on PATH")
    return path


def upstream_path(root):
    return root / UPSTREAM_DIR


def upstream_env(root):
    return root / "env" / f"upstream-{UPSTREAM_REV}"


def ensure_source(root):
    source = upstream_path(root)
    if not source.exists():
        with tempfile.TemporaryDirectory(prefix=".source-", dir=root) as tmp:
            staging = Path(tmp)
            archive = staging / "source.tar.gz"
            with urlopen(UPSTREAM_URL, timeout=60) as response, archive.open("wb") as out:
                shutil.copyfileobj(response, out)
            with tarfile.open(archive) as bundle:
                bundle.extractall(staging, filter="data")
            if not source_ready(staging / UPSTREAM_DIR):
                raise ValueError("Pinned ACE-Step source archive is incomplete")
            (staging / UPSTREAM_DIR).rename(source)
    if not source_ready(source):
        raise ValueError(f"Incomplete ACE-Step source at {source}; move it aside and retry setup")
    return source


def source_ready(source):
    return all((source / path).is_file() for path in (
        "uv.lock", "pyproject.toml", "acestep/models/mlx/dit_model.py"))


def run(command, **kwargs):
    subprocess.run([str(part) for part in command], check=True, **kwargs)


def upstream_environment(root, *, offline):
    env = os.environ.copy()
    env.pop("PYTHONHOME", None)
    env["PYTHONPATH"] = str(upstream_path(root))
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["HF_HUB_OFFLINE"] = env["TRANSFORMERS_OFFLINE"] = "1" if offline else "0"
    return env


def ensure_upstream_env(root, source, uv):
    env_dir = upstream_env(root)
    ready = env_dir / ".acestep-ready"
    executables = [env_dir / "bin" / name for name in ("python", "hf")]
    if not ready.is_file() or not all(os.access(path, os.X_OK) for path in executables):
        ready.unlink(missing_ok=True)
        run([uv, "sync", "--locked", "--python", "3.12"], cwd=source, env={
            **upstream_environment(root, offline=True), "UV_PROJECT_ENVIRONMENT": str(env_dir),
        })
        if not all(os.access(path, os.X_OK) for path in executables):
            raise ValueError(f"Upstream sync did not provide Python and the hf CLI in {env_dir}")
        ready.touch()


def model_files(model):
    name, rev, extra = MODELS[model]
    return name, rev, ("config.json", "configuration_acestep_v15.py", "apg_guidance.py",
                       "silence_latent.pt", *extra)


def files_ready(directory, files):
    return all((directory / name).is_file() and (directory / name).stat().st_size > 0
               for name in files)


def snapshot_ready(directory, repo, revision, files):
    return (directory / f".{repo}-{revision}.ready").is_file() and files_ready(directory, files)


def download_snapshot(root, directory, repo, revision, files):
    if snapshot_ready(directory, repo, revision, files):
        return
    marker = directory / f".{repo}-{revision}.ready"
    marker.unlink(missing_ok=True)
    directory.mkdir(parents=True, exist_ok=True)
    run([upstream_env(root) / "bin" / "hf", "download", f"ACE-Step/{repo}",
         "--revision", revision, "--local-dir", directory, "--include", *files],
        env=upstream_environment(root, offline=False))
    if not files_ready(directory, files):
        raise ValueError(f"Incomplete {repo} snapshot at {directory}; rerun setup to retry")
    marker.touch()


@contextmanager
def work_lock(root):
    import fcntl

    with (root / ".acestep-setup.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        yield


def setup(root, models):
    check_platform()
    ffmpeg = require_program("ffmpeg")
    run([ffmpeg, "-version"], stdout=subprocess.DEVNULL)
    uv = require_program("uv")
    root.mkdir(parents=True, exist_ok=True)
    with work_lock(root):
        source = ensure_source(root)
        ensure_upstream_env(root, source, uv)
        if models:
            download_snapshot(root, root / "models", "Ace-Step1.5", SHARED_REV, SHARED_FILES)
        for model in dict.fromkeys(models):
            name, revision, files = model_files(model)
            download_snapshot(root, root / "models" / name, name, revision, files)
    print(f"Setup ready: {root} (checkpoints selected: {', '.join(dict.fromkeys(models)) or 'none'})")


def preprocess(root, model, dataset, output, max_duration):
    check_platform()
    require_program("ffmpeg")
    if not dataset.is_file():
        raise ValueError(f"Dataset JSON does not exist: {dataset}")
    if output.exists():
        raise ValueError(f"Choose a fresh output directory: {output}")
    if max_duration < 1:
        raise ValueError("--max-duration must be positive")
    name, revision, files = model_files(model)
    models = root / "models"
    py = upstream_env(root) / "bin" / "python"
    if not (source_ready(upstream_path(root)) and py.is_file()
            and (upstream_env(root) / ".acestep-ready").is_file()
            and snapshot_ready(models, "Ace-Step1.5", SHARED_REV, SHARED_FILES)
            and snapshot_ready(models / name, name, revision, files)):
        raise ValueError(f"Run setup --model {model} with the same --work-dir first")

    # Stage PT under the work root for upstream safe-path checks, and stage
    # converted output beside its destination so publication is on one volume.
    output.parent.mkdir(parents=True, exist_ok=True)
    env = upstream_environment(root, offline=True)
    env["ACESTEP_WORK_ROOT"] = str(root)
    with tempfile.TemporaryDirectory(prefix=".preprocess-", dir=root) as temporary, \
            tempfile.TemporaryDirectory(prefix=".export-", dir=output.parent) as export:
        tensors = Path(temporary) / "tensors"
        converted = Path(export) / "tensors"
        run([py, "-m", "acestep.training_v2.cli.train_fixed", "--preprocess",
             "--checkpoint-dir", models, "--model-variant", model, "--device", "mps",
             "--precision", "bf16", "--dataset-json", dataset, "--tensor-output", tensors,
             "--max-duration", max_duration], cwd=root, env=env)
        run([py, Path(__file__).with_name("export_tensors.py"), tensors, converted],
            cwd=root, env=env)
        if output.exists():
            raise ValueError(f"Output appeared during preprocessing: {output}")
        converted.rename(output)
    print(f"Prepared tensors at {output}")


def work_arg(parser):
    parser.add_argument("--work-dir", type=Path, default=os.getenv(
        "ACESTEP_WORK_ROOT", "~/Library/Application Support/acestep-mlx-trainer"),
        help="Setup directory (default: ACESTEP_WORK_ROOT or ~/Library/Application Support/acestep-mlx-trainer)")


def absolute(path):
    return path.expanduser().resolve()


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    setup_p = commands.add_parser("setup", help="Prepare pinned source and separate PyTorch environment")
    work_arg(setup_p)
    setup_p.add_argument("--model", choices=MODELS, action="append", default=[],
                         help="Download this checkpoint and shared assets (repeatable; default: none)")
    prep_p = commands.add_parser("preprocess", help="Convert a dataset JSON and audio into safetensors")
    work_arg(prep_p)
    prep_p.add_argument("--model", choices=MODELS, required=True)
    prep_p.add_argument("--dataset-json", required=True, type=Path)
    prep_p.add_argument("--output", required=True, type=Path)
    prep_p.add_argument("--max-duration", type=int, default=60, help="Maximum audio duration in seconds")
    train_p = commands.add_parser("train", help="Train a LoRA or LoKr adapter from safetensors")
    work_arg(train_p)
    try:
        if argv[:1] == ["train"]:
            check_platform()
            from . import train
            train.add_arguments(train_p)
        args = parser.parse_args(argv)
        root = absolute(args.work_dir)
        if args.command == "setup":
            setup(root, args.model)
        elif args.command == "preprocess":
            preprocess(root, args.model, absolute(args.dataset_json), absolute(args.output),
                       args.max_duration)
        else:
            source = upstream_path(root)
            if not source_ready(source):
                raise ValueError("Run setup with the same --work-dir before training")
            sys.path.insert(0, str(source))
            try:
                train.run_from_args(train_p, args)
            finally:
                sys.path.pop(0)
    except subprocess.CalledProcessError as err:
        parser.exit(1, f"{parser.prog}: {Path(err.cmd[0]).name} failed (exit {err.returncode}); see output above\n")
    except (ImportError, OSError, RuntimeError, ValueError, tarfile.TarError) as err:
        parser.exit(1, f"{parser.prog}: {err}\n")
    except KeyboardInterrupt:
        parser.exit(130, f"{parser.prog}: interrupted\n")


if __name__ == "__main__":
    main()
