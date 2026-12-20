# Reproduce the ACE-Step 1.5 comparison

Follow [Install](../README.md#install), downloading **both** Base 2B and
XL Base plus the shared preprocessing assets. Stay in that Bash shell and
return to the repository root. Use a fresh absolute work directory outside
the checkout. This benchmark uses the locked **upstream environment for both
backends**, matching the measured runs; the MLX trainer launch explicitly
blocks PyTorch imports.

The wrappers read `ACESTEP_WORK_ROOT` (set in Install) and guard host
memory headroom; their thresholds were set for the reference hardware, an
M4 Max with 128 GiB of unified memory. By default each job runs directly.
On a shared machine, set two optional variables:

- `ACESTEP_GPU_RUN`: a command prefix that each GPU job runs under, such as
  your scheduler's lock wrapper. The job's command is appended to it.
- `ACESTEP_GPU_OTHERS`: a shell command that prints one line per GPU job
  other than the benchmark's own, and nothing when there is none. The
  benchmark samples it every two seconds; isolated mode waits for it to
  print nothing before each leg. Without it, every leg's occupancy is
  recorded as unknown.

Do not run the wrappers' internal entry points to bypass the memory
checks. The [benchmark protocol](benchmark.md#protocol) records the matched
settings.

## 1. Build the public fixture

The ten source clips are licensed CC BY 4.0; see the [audio manifest](n0-audio-manifest.json).
Run downloads online. The shared preparation entry point verifies the
frozen hashes before model-specific preprocessing. Stop if a source or
hash has changed.

```bash
cd "$ROOT"
py="$WORK/env/upstream/bin/python"
bash scripts/kit_prepare.sh sources
bash scripts/kit_prepare.sh base
bash scripts/kit_prepare.sh xl_base
```

The exporters preserve all five tensor values and dtypes. Both trainers
use those tensors at full length (1,500 latent frames), even though they
use different file formats. Preprocessing uses BF16 storage; benchmark
training and the controlled parity comparison use FP32.

## 2. Run parity and timing

```bash
bash scripts/n1_parity.sh base --full
bash scripts/n1_parity.sh xl_base --full
bash scripts/phase_a_benchmark.sh reproduce01 isolated
"$py" scripts/phase_a_summary.py "$WORK/logs" reproduce01
```

Check that no other GPU workload is running before timing. Use a fresh
batch tag each time. Keep all 12 status entries, per-leg occupancy samples, and the referenced
MPS raw logs. The driver retains failed legs rather than treating a zero
batch exit as proof all legs passed. Exclude shared or unknown occupancy
from the no-overlap comparison. Compute each leg's throughput as 30 divided
by summed epoch seconds, then divide the median MLX throughput by the median
MPS throughput for each model. Treat backend memory counters separately
from process RSS. See [benchmark results](benchmark.md) for the exact
startup boundary and limitations.

## 3. Optional: check adapter loading

To confirm that a trained adapter loads exactly into upstream PyTorch and
into native MLX inference and changes the generated latents, pass the
checkpoint, one exported fixture tensor and the run's `final/` directory:

```bash
bash scripts/n2_run.sh verify "$WORK/models/acestep-v15-base" \
  "$WORK/data/n2/n0-base/USUAN2300006.safetensors" "$WORK/run01/final"
```
