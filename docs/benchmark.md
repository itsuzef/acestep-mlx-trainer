# ACE-Step 1.5 MLX vs PyTorch MPS

For setup, public fixture preparation and parity commands, see the
[reproduction guide](reproduce.md).

## Protocol

Apple M4 Max, 128 GiB unified memory. The workloads are Base 2B and XL Base
(not Turbo), using the model and upstream revisions pinned in
[Install](../README.md#install) and the public audio in the
[fixture manifest](n0-audio-manifest.json). Verified on CPU before the
repeat run: for each variant, all ten exported samples match their upstream
source tensors exactly in all five inputs, including dtype, and each has
1,500 latent frames (60 seconds). No 259-frame crop is applied.

Each leg starts a fresh process: FP32, 3 epochs × 10 updates, batch size 1,
rank 16 / alpha 32, constant LR 1e-4, AdamW weight decay 0.01, gradient
clip norm 1.0. The benchmark measures the two actual trainer paths, not
identical kernels or random streams. The independent RNG streams mean the
epoch losses are not a numerical parity test.

```sh
/bin/bash scripts/phase_a_benchmark.sh repeats01
```

The driver runs Base before XL, alternating which backend runs first by
repeat, and acquires the GPU anew for each leg. The reference host ran each
leg through a two-slot GPU queue. The driver preserves guard failures and
records occupancy every two seconds (see the
[reproduction guide](reproduce.md) for the optional variables). Occupied
runs are useful for operational throughput, but not for an isolated-GPU
speedup claim. The backends' memory counters are not comparable estimates
of total unified memory; report them alongside process peak RSS, not
instead of it.

## Three repeats per model and backend (no queue overlap sampled)

Both GPU queue slots were free at launch. All 12 fresh processes completed 30
updates each. No other holder appeared in the two-second queue samples.
This checks the managed queue, not unqueued Metal activity, brief overlap
between samples, or other system load. Cache state was not reset.

Startup measures entry into the Python runner to the start of epoch 1
(inferred from the first upstream epoch event for MPS, recorded directly
for MLX); it excludes queue time and interpreter launch and is not a
cold-start benchmark. Epoch times use each trainer's own timers.

| Model | Backend, repeat | Startup (s) | Epoch times (s) | Steps/s | Process wall (s) | RSS / backend peak (GiB) |
| --- | --- | ---: | --- | ---: | ---: | --- |
| Base 2B | MPS 1 | 15.78 | 12.79 / 12.95 / 13.64 | 0.762 | 57.53 | 13.82 / 11.50 / 9.96 |
| Base 2B | MPS 2 | 4.72 | 43.83 / 31.11 / 26.83 | 0.295 | 110.79 | 13.82 / 11.50 / 9.89 |
| Base 2B | MPS 3 | 4.50 | 24.15 / 22.04 / 20.99 | 0.447 | 74.58 | 13.82 / 11.50 / 9.88 |
| Base 2B | MLX 1 | 0.28 | 7.35 / 7.63 / 9.33 | 1.235 | 24.89 | 1.27 / 12.58 |
| Base 2B | MLX 2 | 0.23 | 10.59 / 13.00 / 19.95 | 0.689 | 44.18 | 1.34 / 12.58 |
| Base 2B | MLX 3 | 0.23 | 12.83 / 13.47 / 13.66 | 0.751 | 40.51 | 1.39 / 12.58 |
| XL Base | MPS 1 | 41.11 | 50.30 / 48.81 / 53.79 | 0.196 | 198.30 | 0.85 / 20.90 / 19.61 |
| XL Base | MPS 2 | 9.41 | 54.59 / 53.82 / 54.28 | 0.184 | 176.56 | 0.90 / 20.90 / 19.59 |
| XL Base | MPS 3 | 5.91 | 52.46 / 53.50 / 53.45 | 0.188 | 169.86 | 0.90 / 20.90 / 19.54 |
| XL Base | MLX 1 | 2.40 | 37.08 / 40.05 / 39.60 | 0.257 | 119.80 | 15.69 / 29.66 |
| XL Base | MLX 2 | 2.68 | 37.27 / 36.71 / 37.09 | 0.270 | 114.44 | 15.69 / 29.66 |
| XL Base | MLX 3 | 0.56 | 34.51 / 36.06 / 35.83 | 0.282 | 107.60 | 15.69 / 29.66 |

Report RSS and MLX allocator peak separately; MPS entries list RSS,
sampled driver allocation, and sampled live tensor allocation. None is
a comparable total-system memory measurement.

| Model | Median MPS steps/s | Median MLX steps/s | MLX / MPS | Median startup MLX / MPS (s) |
| --- | ---: | ---: | ---: | ---: |
| Base 2B | 0.447 | 0.751 | **1.68×** | 0.23 / 4.72 |
| XL Base | 0.188 | 0.270 | **1.44×** | 2.40 / 9.41 |

An earlier single-run **1.95×** Base result is superseded for this protocol,
not reproduced as a fixed multiplier. Base throughput varied and the
observed intervals overlapped; all measured XL MLX legs exceeded all
measured XL MPS legs. Do not pool these results with the shared-GPU runs.

Raw logs are not included in this repository. Reproduction and parsing
(use a fresh run tag):

```sh
/bin/bash scripts/phase_a_benchmark.sh fresh-tag isolated
python scripts/phase_a_summary.py "$ACESTEP_WORK_ROOT/logs" fresh-tag
```

## Completed pilots (shared GPU; not counted as repeats)

| Base 2B | Epoch seconds | Steps/s | Process wall, excluding queue | Peak RSS GiB | Backend peak GiB |
| --- | --- | ---: | ---: | ---: | --- |
| MLX | 53.93 / 63.18 / 63.23 | 0.166 | 186.23 s | 0.99 | 12.58 MLX allocator |
| MPS | 139.76 / 123.25 / 123.23 | 0.078 | 443.45 s | 13.82 | 11.51 sampled driver; 10.05 sampled live |

Both pilots completed 30 steps. They measure shared-GPU throughput with
another workload present; the 2.14× ratio of summed epoch times does
not validate the earlier one-run 1.95× ratio. Startup was not
instrumented separately in the pilots; subtracting epoch time from wall
would mix startup with checkpoints and shutdown.

## Three repeats per model and backend (shared GPU)

Every leg completed 30 optimizer steps. Every queue sample that showed
the benchmark holding a slot also showed another job holding the other. The load imposed
by the other job was not controlled. These are operational measurements,
not an isolated comparison; do not mix them with the pilots.

| Model | Backend, repeat | Epoch times (s) | Steps/s | Process wall (s) | RSS / backend peak (GiB) |
| --- | --- | --- | ---: | ---: | --- |
| Base 2B | MPS 1 | 43.99 / 44.44 / 41.85 | 0.230 | 194.41 | 13.82 / 11.51 / 10.01 |
| Base 2B | MPS 2 | 46.40 / 42.14 / 44.49 | 0.226 | 172.40 | 13.82 / 11.51 / 10.01 |
| Base 2B | MPS 3 | 42.21 / 43.46 / 40.32 | 0.238 | 183.82 | 13.82 / 11.51 / 10.05 |
| Base 2B | MLX 1 | 19.02 / 18.56 / 18.38 | 0.536 | 58.20 | 1.11 / 12.58 |
| Base 2B | MLX 2 | 19.10 / 18.32 / 18.41 | 0.537 | 57.98 | 1.10 / 12.58 |
| Base 2B | MLX 3 | 21.10 / 18.52 / 18.59 | 0.515 | 60.25 | 1.18 / 12.58 |
| XL Base | MPS 1 | 90.09 / 86.06 / 84.34 | 0.115 | 344.83 | 0.86 / 20.90 / 19.72 |
| XL Base | MPS 2 | 88.74 / 84.16 / 84.72 | 0.116 | 316.81 | 0.88 / 20.90 / 19.66 |
| XL Base | MPS 3 | 91.08 / 85.79 / 95.54 | 0.110 | 334.98 | 0.86 / 20.90 / 19.66 |
| XL Base | MLX 1 | 45.33 / 43.64 / 46.12 | 0.222 | 139.49 | 15.69 / 29.66 |
| XL Base | MLX 2 | 45.62 / 45.15 / 45.12 | 0.221 | 142.33 | 15.69 / 29.66 |
| XL Base | MLX 3 | 47.69 / 48.38 / 50.50 | 0.205 | 149.57 | 15.60 / 29.66 |

Throughput is 30 divided by summed epoch time. Wall excludes queue time,
and includes setup, checkpoint saves and shutdown. Memory entries are RSS /
sampled driver / sampled live tensor for MPS, and RSS / allocator peak for
MLX. Do not add these figures or compare them as total unified-memory use.

The ratio of median observed MLX to MPS throughput was **2.33× (2B)**
and **1.92× (XL)**. MLX was faster in every measured leg. The earlier
1.95× Base result is not a general performance constant. The repeat
results establish throughput under the observed shared load only.

## Full-frame numerical parity

Run `bash scripts/n1_parity.sh base --full` and
`bash scripts/n1_parity.sh xl_base --full`. These tests hold one public
1,500-frame sample, the FP32 input tensors, noise, timestep and one
nonzero rank-16 LoRA layer fixed; CFG dropout is disabled for this check.
Output is the decoder velocity tensor, not sampled waveform parity.

| Model | MPS / MLX loss | Output relative L2 | Max abs. output error | Worst adapter gradient relative L2 |
| --- | --- | ---: | ---: | ---: |
| Base 2B | 0.966568053 / 0.966568053 | 2.46e-6 | 1.34e-5 | 2.60e-6 |
| XL Base | 0.973250806 / 0.973250806 | 2.28e-6 | 3.00e-5 | 1.49e-5 |

Both passed the loss tolerance (1e-6 absolute + 1e-4 relative), velocity
relative L2 ≤ 1e-3, and adapter-gradient relative L2 ≤ 5e-3 with cosine
≥ 0.9999. This is a fixed-input parity check, not evidence that independently
seeded multi-epoch training reaches the same weights.
