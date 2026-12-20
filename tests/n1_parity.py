"""Integration parity test on one real preprocessed sample and full Base 2B."""
import argparse
import gc
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np

RANK, ALPHA = 16, 32
TARGET = "layers.0.self_attn.v_proj"
FRAMES = 259  # Odd patch tail plus at least one masked sliding-window pair.
LOSS_RTOL, LOSS_ATOL = 1e-4, 1e-6
GRAD_REL_L2, GRAD_MIN_COS = 5e-3, 0.9999
BATCH_KEYS = ("target_latents", "attention_mask", "encoder_hidden_states",
              "encoder_attention_mask", "context_latents")


def fixture(path, frames):
    import torch

    tensors = torch.load(path, map_location="cpu", weights_only=True)
    sample = {}
    for key in BATCH_KEYS:
        x = tensors[key].float().numpy()
        if key in {"target_latents", "attention_mask", "context_latents"}:
            if frames is not None and len(x) < frames:
                raise ValueError(f"{key} has fewer than {frames} frames")
            x = x[:frames]
        sample[key] = np.ascontiguousarray(x[None])
    rng = np.random.default_rng(42)
    noise = rng.standard_normal(sample["target_latents"].shape, dtype=np.float32)
    t = np.array([0.375], dtype=np.float32)
    return sample, noise, t, rng


def reference(checkpoint, batch, noise, timestep, rng, memory_gib):
    import torch
    from acestep.training_v2 import fixed_lora_module as fixed
    from acestep.training_v2.configs import LoRAConfigV2, TrainingConfigV2
    from acestep.training_v2.model_loader import load_decoder_for_training

    device = torch.device("mps")
    if not torch.backends.mps.is_available():
        raise RuntimeError("PyTorch MPS is required")
    torch.mps.set_per_process_memory_fraction(memory_gib * (1 << 30) / torch.mps.recommended_max_memory())
    model = load_decoder_for_training(checkpoint.parent, checkpoint.name, str(device), "fp32")
    module = fixed.FixedLoRAModule(
        model, LoRAConfigV2(r=RANK, alpha=ALPHA, dropout=0., target_modules=[TARGET]),
        TrainingConfigV2(cfg_ratio=0., gradient_checkpointing=False),
        device, torch.float32,
    ).to(device).train()
    params = {name.split(".")[-3]: p for name, p in module.named_parameters()
              if p.requires_grad}
    assert set(params) == {"lora_A", "lora_B"}
    weights = {name: rng.standard_normal(tuple(p.shape), dtype=np.float32) * np.float32(.01)
               for name, p in params.items()}
    with torch.no_grad():
        for name, p in params.items():
            p.copy_(torch.from_numpy(weights[name]))
    batch = {k: torch.from_numpy(v) for k, v in batch.items()}
    noise = torch.from_numpy(noise).to(device)
    t = torch.from_numpy(timestep).to(device)
    captured = []
    def capture(_decoder, _args, outputs):
        captured.append(outputs[0].detach().cpu().numpy().copy())

    hook = module.model.decoder.register_forward_hook(capture)
    with hook, patch.object(fixed, "sample_timesteps", return_value=(t, t)) as time_mock, \
         patch.object(torch, "randn_like", return_value=noise) as noise_mock:
        loss = module.training_step(batch)
    time_mock.assert_called_once()
    noise_mock.assert_called_once()
    loss.backward()
    return loss.item(), {k: p.grad.detach().cpu().numpy().copy() for k, p in params.items()}, weights, captured[0]


def candidate(checkpoint, batch, noise, timestep, weights, memory_gib):
    import mlx.core as mx
    import mlx.nn as nn
    from mlx.utils import tree_flatten
    from acestep_mlx.training import LoRALinear, flow_velocity, load_decoder

    if not mx.metal.is_available():
        raise RuntimeError("MLX Metal is required")
    mx.set_default_device(mx.gpu)
    mx.set_memory_limit(memory_gib * (1 << 30))
    mx.set_cache_limit(1 << 30)
    model = load_decoder(checkpoint)
    model.freeze()
    attention = model.layers[0].self_attn
    attention.v_proj = LoRALinear(attention.v_proj, mx.array(weights["lora_A"]),
                                  mx.array(weights["lora_B"]), ALPHA)
    attention.v_proj.unfreeze(keys=["a", "b"])
    model.train()
    assert model.training and attention.v_proj.training
    expected = {f"{TARGET}.{k}": f"lora_{k.upper()}" for k in ("a", "b")}
    assert set(dict(tree_flatten(model.trainable_parameters()))) == set(expected)
    batch = {k: mx.array(v) for k, v in batch.items()}
    noise, timestep = mx.array(noise), mx.array(timestep)
    def loss_with_output(model):
        velocity = flow_velocity(model, batch, noise, timestep)
        error = velocity.astype(mx.float32) - (noise - batch["target_latents"]).astype(mx.float32)
        return mx.mean(mx.square(error)), velocity
    (loss, velocity), grads = nn.value_and_grad(model, loss_with_output)(model)
    mx.eval(loss, grads, velocity)
    return loss.item(), {expected[k]: np.array(v) for k, v in tree_flatten(grads)}, np.array(velocity)


def test_parity(checkpoint, sample, frames=FRAMES, memory_gib=14):
    import torch

    batch, noise, timestep, rng = fixture(sample, frames)
    ref_loss, ref_grads, weights, ref_output = reference(checkpoint, batch, noise, timestep, rng, memory_gib)
    gc.collect()
    torch.mps.empty_cache()
    print(f"PyTorch loss: {ref_loss:.9f}; starting MLX", flush=True)
    mlx_loss, mlx_grads, mlx_output = candidate(checkpoint, batch, noise, timestep, weights, memory_gib)
    results = {"torch_loss": ref_loss, "mlx_loss": mlx_loss, "grads": {}}
    for key, p in ref_grads.items():
        q = mlx_grads[key]
        assert p.shape == q.shape and np.isfinite(p).all() and np.isfinite(q).all()
        p, q = p.astype(np.float64).ravel(), q.astype(np.float64).ravel()
        p_norm, q_norm = np.linalg.norm(p), np.linalg.norm(q)
        assert min(p_norm, q_norm) > 1e-8, f"Degenerate gradient for {key}"
        results["grads"][key] = {
            "ref_norm": p_norm, "mlx_norm": q_norm,
            "rel_l2": np.linalg.norm(q - p) / p_norm,
            "cosine": np.dot(p, q) / (p_norm * q_norm),
        }
    assert ref_output.shape == mlx_output.shape
    assert np.isfinite(ref_output).all() and np.isfinite(mlx_output).all()
    p, q = ref_output.astype(np.float64).ravel(), mlx_output.astype(np.float64).ravel()
    results["output"] = {
        "shape": list(ref_output.shape),
        "rel_l2": np.linalg.norm(q - p) / np.linalg.norm(p),
        "max_abs": np.max(np.abs(q - p)),
    }
    print(json.dumps(results), flush=True)
    assert results["output"]["rel_l2"] <= 1e-3
    np.testing.assert_allclose(mlx_loss, ref_loss, rtol=LOSS_RTOL, atol=LOSS_ATOL)
    for key, row in results["grads"].items():
        assert row["rel_l2"] <= GRAD_REL_L2, (key, row)
        assert row["cosine"] >= GRAD_MIN_COS, (key, row)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("sample", type=Path)
    parser.add_argument("--full", action="store_true")
    parser.add_argument("--memory-gib", type=int, default=14)
    args = parser.parse_args()
    test_parity(args.checkpoint, args.sample, None if args.full else FRAMES, args.memory_gib)
