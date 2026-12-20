# ACE-Step 1.5 adapter training on Apple Silicon

This implementation trains Base 2B and XL Base adapters with MLX, without
PyTorch in the training process. It consumes tensors exported from upstream
preprocessing and writes adapters for the upstream format. The addition
is an ACE-Step-specific training path, not the first native MLX trainer
for text-to-music: [Stable Audio 3 already ships one](prior-art.md).

- **Parity:** On a controlled, full 1,500-frame FP32 sample for each
  model, MLX and the pinned PyTorch MPS trainer returned identical scalar
  loss at reported precision. Relative L2 error of the full decoder
  velocity was 2.46e-6 for Base and 2.28e-6 for XL; the tested adapter
  gradients also passed. This does not establish identical waveform
  generation or training trajectories.
- **Speed, startup and memory:** Across three full-length, 30-step repeats
  per backend and model with no other queue holder sampled, median MLX
  throughput was **1.68× MPS for Base 2B** and **1.44× for XL Base**.
  Median startup to epoch 1 was 0.23 vs 4.72 s (Base) and 2.40 vs
  9.41 s (XL), excluding queue and interpreter launch. The separate
  shared-GPU runs yielded 2.33× and 1.92×; neither set establishes
  an earlier single-run 1.95× as a general speedup. In the no-overlap batch,
  MLX allocator peaks were 12.58 and 29.66 GiB; sampled MPS driver
  peaks were 11.50 and 20.90 GiB. None of these counters establish
  relative total unified-memory use.
  See [benchmark protocol and per-run measurements](benchmark.md).
- **Scope:** These results cover training parity, throughput, startup
  and memory counters. They do not evaluate the musical quality of
  generated audio or of trained adapters.

The project code is MIT. Weights are not distributed.
