"""Read/write the fixed-rank, standard PEFT LoRA subset for ACE-Step."""
import json
import math
from pathlib import Path

import mlx.core as mx
from mlx.utils import tree_flatten

from .training import LoRALinear

TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj")
PREFIX = "base_model.model."


def projection_paths(decoder, targets=TARGETS):
    return {f"layers.{i}.{kind}.{name}": (getattr(block, kind), name)
            for i, block in enumerate(decoder.layers)
            for kind in ("self_attn", "cross_attn")
            for name in targets}


def insert_trainable(decoder, rank, alpha):
    decoder.freeze()
    for parent, name in projection_paths(decoder).values():
        linear = getattr(parent, name)
        out_dim, in_dim = linear.weight.shape
        bound = 1 / math.sqrt(in_dim)
        a = mx.random.uniform(-bound, bound, shape=(rank, in_dim))
        b = mx.zeros((out_dim, rank), dtype=mx.float32)
        block = LoRALinear(linear, a, b, alpha)
        setattr(parent, name, block)
        block.unfreeze(keys=["a", "b"])


def save_adapter(decoder, directory: Path, checkpoint, rank, alpha):
    tensors = {}
    for key, value in tree_flatten(decoder.trainable_parameters()):
        path, sep, factor = key.rpartition(".")
        if not sep or factor not in ("a", "b"):
            raise ValueError(f"Unexpected trainable weight: {key}")
        tensors[f"{PREFIX}{path}.lora_{factor.upper()}.weight"] = value
    if not tensors:
        raise ValueError("No LoRA tensors to save")
    directory.mkdir(parents=True)
    mx.save_safetensors(str(directory / "adapter_model.safetensors"), tensors,
                        metadata={"format": "pt"})
    config = {"peft_type": "LORA", "task_type": "FEATURE_EXTRACTION",
              "base_model_name_or_path": checkpoint.name, "inference_mode": True,
              "r": rank, "lora_alpha": alpha, "lora_dropout": 0.0,
              "target_modules": sorted(TARGETS), "bias": "none",
              "fan_in_fan_out": False, "use_dora": False, "use_rslora": False}
    (directory / "adapter_config.json").write_text(json.dumps(config, indent=2) + "\n")


def load_adapter(decoder, directory: Path):
    """Apply an exported PEFT adapter to a fresh native inference decoder."""
    cfg = json.loads((directory / "adapter_config.json").read_text())
    flags = ("use_rslora", "use_dora", "fan_in_fan_out", "rank_pattern", "alpha_pattern",
             "lora_bias", "modules_to_save")
    if cfg["peft_type"] != "LORA" or cfg["bias"] != "none" or any(cfg.get(k) for k in flags):
        raise ValueError("Only standard uniform-rank LoRA without bias is supported")
    paths = projection_paths(decoder, tuple(cfg["target_modules"]))
    weights = mx.load(str(directory / "adapter_model.safetensors"))
    expected = {f"{PREFIX}{key}.lora_{factor}.weight" for key in paths for factor in "AB"}
    if not expected or set(weights) != expected:
        raise ValueError("Adapter weight keys do not match target projections")
    rank, alpha = cfg["r"], cfg["lora_alpha"]
    pending = []
    for key, (parent, name) in paths.items():
        a, b = (weights[f"{PREFIX}{key}.lora_{factor}.weight"] for factor in "AB")
        base = getattr(parent, name)
        out_dim, in_dim = base.weight.shape
        if a.shape != (rank, in_dim) or b.shape != (out_dim, rank):
            raise ValueError(f"Adapter shape mismatch: {key}")
        pending.append((parent, name, base, a, b))
    for parent, name, base, a, b in pending:
        block = LoRALinear(base, a.astype(mx.float32), b.astype(mx.float32), alpha)
        block.freeze()
        block.eval()
        setattr(parent, name, block)
    return len(paths)
