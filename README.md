# acestep-mlx-trainer

Train ACE-Step 1.5 Base 2B and XL Base LoRA/LoKr adapters on Apple Silicon. Training runs in MLX without PyTorch; upstream preprocessing still needs PyTorch.

| Model | Median training throughput vs. PyTorch MPS | Median startup to epoch 1 (MLX / MPS) |
| -- | -- | -- |
| Base 2B | 1.68× | 0.23 s / 4.72 s |
| XL Base | 1.44× | 2.40 s / 9.41 s |

One M4 Max; three matched full-length, 30-step runs per model and backend, with no other queue holder sampled. Startup excludes queue time and interpreter launch. The [technical report](<docs/report.md>) covers controlled numerical parity; these results do not measure audio quality.

## Adapter off / on demo


**Adapter off**

https://github.com/user-attachments/assets/dc1967fe-3cb7-46a1-80cd-1b7dab559d89

**Adapter on**


https://github.com/user-attachments/assets/c83f8b3e-486d-4bbf-a6a2-32a00108eda8



[Adapter off (25-second WAV)](https://raw.githubusercontent.com/itsuzef/acestep-mlx-trainer/main/docs/assets/adapter-demo/adapter-off.wav) · [Adapter on (25-second WAV)](https://raw.githubusercontent.com/itsuzef/acestep-mlx-trainer/main/docs/assets/adapter-demo/adapter-on.wav)

Same ACE-Step Base 2B checkpoint, prompt, seed, and inference settings. Both clips use ACE-Step’s PyTorch MPS inference. Only the MLX-trained LoRA adapter is switched off or on. This is not an audio-quality comparison between MLX and PyTorch.

Training sources: music by Kevin MacLeod (Incompetech), licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). See [track credits](docs/assets/adapter-demo/training-sources.json) and [render provenance](docs/assets/adapter-demo/provenance.json).

## Quick start: installed CLI

Use an Apple Silicon Mac running macOS 26 or later, [uv](https://docs.astral.sh/uv/),
and FFmpeg on PATH. Install from a locally built wheel:

```bash
uv build
uv tool install --python 3.12 dist/acestep_mlx_trainer-0.1.0-py3-none-any.whl
acestep-mlx-trainer --help
```

Set a dedicated work directory on a volume with room for weights and outputs.
`setup` without `--model` installs the pinned upstream source and its separate
locked PyTorch environment, without fetching model weights. Select `base`,
`xl_base`, or pass both flags to fetch both, plus the shared VAE and text
encoder. Rerun the same command to retry an interrupted download; setup skips
completed snapshots whose required files are still present.

```bash
export ACESTEP_WORK_ROOT="$HOME/ACE-Step work"
acestep-mlx-trainer setup --model base
```

Before preprocessing, verify the model terms for your use and review the
downloaded upstream model code. The model snapshots do not carry the trainer's
MIT license. No weights or audio are bundled. Create a dataset JSON with the
[pinned upstream LoRA tutorial](https://github.com/ace-step/ACE-Step-1.5/blob/ca1e85fe9430179831e6bc6be790c332190a3866/docs/en/LoRA_Training_Tutorial.md);
use absolute paths for audio in the dataset.

```bash
acestep-mlx-trainer preprocess --model base --dataset-json "$ACESTEP_WORK_ROOT/dataset.json" \
  --output "$ACESTEP_WORK_ROOT/tensors-base"
acestep-mlx-trainer train "$ACESTEP_WORK_ROOT/models/acestep-v15-base" \
  "$ACESTEP_WORK_ROOT/tensors-base" "$ACESTEP_WORK_ROOT/run01" --epochs 1 --max-frames 259
```

Preprocessing runs offline after setup, in the upstream PyTorch environment.
Training uses only the MLX tool environment and writes adapters to `run01/final/`.
Use fresh output directories. For XL, preprocess with `--model xl_base` and
train with `models/acestep-v15-xl-base` and the XL tensors; budget enough
unified memory (the cropped XL smoke test uses `--memory-gib 24`). See
`acestep-mlx-trainer train --help` for LoKr and resumable LoRA options.
The commands also accept `--work-dir` in place of `ACESTEP_WORK_ROOT`.

The following sections describe the manual repository workflow. For the public
benchmark, see the [reproduction guide](<docs/reproduce.md>).

## Install

Use an Apple Silicon Mac running macOS 26 or later with enough free unified memory and disk space,
[uv](<https://docs.astral.sh/uv/>), and FFmpeg on PATH for upstream audio
preprocessing. The commands use Python 3.12 and two separate environments:
one for training without PyTorch, and one for preprocessing and reference
runs. Start a Bash shell from this repository's root:

```bash
ROOT="$PWD"
export WORK="$HOME/acestep-work"  # choose a volume with space for weights and outputs
mkdir -p "$WORK"/{sources,cache/tmp}
export ACESTEP_WORK_ROOT="$WORK"
REV=ca1e85fe9430179831e6bc6be790c332190a3866
curl -fL "https://codeload.github.com/ace-step/ACE-Step-1.5/tar.gz/$REV" -o "$WORK/upstream.tar.gz"
tar -xzf "$WORK/upstream.tar.gz" -C "$WORK"
UP="$WORK/ACE-Step-1.5-$REV"
uv venv --python 3.12 "$WORK/mlx-env"
uv pip sync --python "$WORK/mlx-env/bin/python" "$ROOT/requirements-mlx.txt"
(cd "$UP" && UV_PROJECT_ENVIRONMENT="$WORK/env/upstream" uv sync --locked --python 3.12)
printf '%s\n' "$UP" > "$WORK/sources/upstream-path"
export PYTHONPATH="$ROOT:$UP"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
```

Download the original checkpoints with offline mode disabled for these commands. Choose Base 2B,
XL Base, or both. Keep the exact directory names:

```bash
HF_HUB_OFFLINE=0 "$WORK/env/upstream/bin/hf" download ACE-Step/Ace-Step1.5 \
  --revision 19671f406d603126926c1b7e2adc169acbcade22 \
  --include 'vae/*' 'Qwen3-Embedding-0.6B/*' --local-dir "$WORK/models"
HF_HUB_OFFLINE=0 "$WORK/env/upstream/bin/hf" download ACE-Step/acestep-v15-base \
  --revision e432212fec32b8965a14ffa57ae653438d6abd14 \
  --local-dir "$WORK/models/acestep-v15-base"
HF_HUB_OFFLINE=0 "$WORK/env/upstream/bin/hf" download ACE-Step/acestep-v15-xl-base \
  --revision 220c1166efbdd9583eafcb12eb160594bbfcb241 \
  --local-dir "$WORK/models/acestep-v15-xl-base"
```

Review the official snapshot's model code before upstream preprocessing loads
it. No model weights are included or redistributed. The pinned weight snapshots had no LICENSE file; the
upstream **code** is MIT. Verify weight terms for your use independently.

Verify the trainer imports in the MLX-only environment (no weights needed):

```bash
"$WORK/mlx-env/bin/python" -m acestep_mlx.train --help
"$WORK/mlx-env/bin/python" -m unittest tests/test_offline.py
```

The unit tests check the LoRA and LoKr file formats, resume snapshots and
benchmark log parsing on toy modules. The parity and adapter-loading checks
in the [reproduction guide](<docs/reproduce.md>) need the downloaded weights.

## Prepare data

Provide audio you have rights to use. Follow the upstream [LoRA training](<https://github.com/ace-step/ACE-Step-1.5/blob/ca1e85fe9430179831e6bc6be790c332190a3866/docs/en/LoRA_Training_Tutorial.md>)
[tutorial](<https://github.com/ace-step/ACE-Step-1.5/blob/ca1e85fe9430179831e6bc6be790c332190a3866/docs/en/LoRA_Training_Tutorial.md>)
to curate a dataset JSON. Generate tensors with the same model variant you
plan to train; do not reuse 2B conditioning tensors for XL. Example:

```bash
cd "$WORK"  # keep the tensor directory under the project safe root
"$WORK/env/upstream/bin/python" -m acestep.training_v2.cli.train_fixed --preprocess \
  --checkpoint-dir "$WORK/models" --model-variant base --device mps --precision bf16 \
  --dataset-json "$WORK/dataset.json" --tensor-output "$WORK/tensors-pt" --max-duration 60
"$WORK/env/upstream/bin/python" "$ROOT/scripts/n2_export_tensors.py" \
  "$WORK/tensors-pt" "$WORK/tensors"
```

Use `--model-variant xl_base` for XL **preprocessing** and choose distinct
paths for the XL tensors. Save only fresh output paths when switching models. The CPU conversion
copies tensor values and dtypes, removes descriptive metadata, and writes
safetensors. It is the last step that needs PyTorch before training.

## Train

```bash
"$WORK/mlx-env/bin/python" -m acestep_mlx.train \
  "$WORK/models/acestep-v15-base" "$WORK/tensors" "$WORK/run01" \
  --epochs 1 --max-frames 259
```

This is a cropped smoke test, not the full-length benchmark. On a shared
host, use its GPU scheduler and memory guards. Increase or remove the frame
limit only if free memory permits.
Use a new output directory per run. For XL pass the XL model directory and the
tensors preprocessed for XL; set the MLX memory budget with `--memory-gib` (24
GiB for the XL smoke-test protocol, besides other system memory). For LoKr add
`--adapter lokr`; this supports only the fixed-factor, two-dense-factor
LyCORIS subset, not every LyCORIS configuration. Each epoch and `final/`
contains adapter weights only, not resumable optimizer state.

## Use the adapter

* **Upstream PyTorch:** initialize the same checkpoint and device as usual,
  then select the run's `final/` directory in ACE-Step's LoRA UI or call
  `handler.load_lora("/path/to/run01/final")`. Use the PyTorch diffusion
  backend in that UI. LoKr needs the upstream LyCORIS dependency.
* **Native MLX:** load the same base decoder and apply the adapter before
  running the native ACE-Step sampler:

  ```python
  from pathlib import Path
  from acestep_mlx.training import load_decoder
  from acestep_mlx.adapter import load_adapter  # for LoKr: from acestep_mlx.lokr import load as load_adapter
  from acestep.models.mlx.dit_generate import mlx_generate_diffusion
  
  decoder = load_decoder(Path("/path/to/models/acestep-v15-base"))
  decoder.eval()
  load_adapter(decoder, Path("/path/to/run01/final"))
  # Prepared arrays from ACE-Step's conditioning pipeline:
  result = mlx_generate_diffusion(decoder, encoder_hidden_states_np,
                                  context_latents_np, latent_shape, seed=42)
  ```

## Reproduce the benchmark

The [reproduction guide](<docs/reproduce.md>) builds the public ten-clip fixture,
checks its audio hashes, runs full-frame parity, and reproduces the matched
MLX/MPS benchmark using the same work directory. It needs no private data.

See the [technical report](<docs/report.md>), [benchmark](<docs/benchmark.md>),
and [prior-art review](<docs/prior-art.md>). This project is not affiliated with
ACE-Step. Source code is [MIT](<LICENSE>); model terms are separate.
