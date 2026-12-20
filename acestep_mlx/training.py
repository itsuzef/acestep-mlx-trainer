"""Pure MLX pieces for the fixed flow-matching DiT training path.

Decoder architecture: ACE-Step upstream acestep/models/mlx/dit_model.py (MIT).
Weight layouts and objective follow upstream dit_convert.py and
training_v2/fixed_lora_module.py, respectively (MIT, Copyright 2026 ACEStep).
"""
from pathlib import Path
from types import SimpleNamespace
import json

import mlx.core as mx
import mlx.nn as nn


def checkpoint_tensors(checkpoint: Path, accept):
    """Load selected keys from a single or HF-indexed safetensors checkpoint."""
    index = checkpoint / "model.safetensors.index.json"
    if not index.is_file():
        yield from ((k, v) for k, v in mx.load(str(checkpoint / "model.safetensors")).items()
                    if accept(k))
        return
    files = {}
    for key, filename in json.loads(index.read_text())["weight_map"].items():
        if accept(key):
            if Path(filename).name != filename or not filename.endswith(".safetensors"):
                raise ValueError(f"Invalid checkpoint shard: {filename}")
            files.setdefault(filename, []).append(key)
    for filename, keys in files.items():
        weights = mx.load(str(checkpoint / filename))
        yield from ((key, weights[key]) for key in keys)


def load_decoder(checkpoint: Path, dtype=mx.float32):
    """Load the pinned 2B or XL decoder without torch or weight conversion on disk."""
    from acestep.models.mlx.dit_model import MLXDiTDecoder

    config = SimpleNamespace(**json.loads((checkpoint / "config.json").read_text()))
    if config.model_type != "acestep" or not config.use_sliding_window:
        raise ValueError("Expected an ACE-Step decoder with its configured sliding window")
    decoder = MLXDiTDecoder.from_config(config)
    weights = []
    for key, tensor in checkpoint_tensors(checkpoint, lambda k: k.startswith("decoder.")
                                         and "rotary_emb" not in k):
        key = key.removeprefix("decoder.")
        if key.startswith("proj_in.1."):
            key = key.replace("proj_in.1.", "proj_in.", 1)
            if key.endswith(".weight"):
                tensor = tensor.transpose(0, 2, 1)
        elif key.startswith("proj_out.1."):
            key = key.replace("proj_out.1.", "proj_out.", 1)
            if key.endswith(".weight"):
                tensor = tensor.transpose(1, 2, 0)
        weights.append((key, tensor.astype(dtype)))
    decoder.load_weights(weights, strict=True)
    mx.eval(decoder.parameters())
    decoder.materialize_static_buffers()
    return decoder


class LoRALinear(nn.Module):
    """PEFT layout: A is [rank, in], B is [out, rank]. Keep both in fp32."""

    def __init__(self, base, a, b, alpha):
        super().__init__()
        self.base = base
        self.a = a
        self.b = b
        self.scale = alpha / a.shape[0]
        self.base.freeze()

    def __call__(self, x):
        out = self.base(x)
        delta = (x.astype(self.a.dtype) @ self.a.T) @ self.b.T
        return out + (self.scale * delta).astype(out.dtype)


def flow_velocity(decoder, batch, noise, timestep):
    """Fixed V2 objective given shared draws; CFG is applied before calling."""
    clean = batch["target_latents"]
    t = timestep[:, None, None]
    noisy = t * noise + (1 - t) * clean
    # The pinned non-Flash PyTorch decoder discards both incoming padding
    # masks, retains bidirectional sliding geometry and disables its cache
    # in training. Match that here rather than introducing new semantics.
    velocity, _ = decoder(
        hidden_states=noisy, timestep=timestep, timestep_r=timestep,
        encoder_hidden_states=batch["encoder_hidden_states"],
        context_latents=batch["context_latents"], use_cache=False,
    )
    return velocity


def flow_loss(decoder, batch, noise, timestep):
    velocity = flow_velocity(decoder, batch, noise, timestep)
    error = velocity.astype(mx.float32) - (noise - batch["target_latents"]).astype(mx.float32)
    return mx.mean(mx.square(error))
