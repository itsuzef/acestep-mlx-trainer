"""Native MLX full-factor Kronecker adapters, using LyCORIS wire conventions.

References: Apache-2.0 LyCORIS modules/lokr.py (weight naming and layout)
and MIT ACE-Step lora/lifecycle.py (safetensors metadata contract).
Only the two-dense-factor linear subset is implemented.
"""
import json
import math

import mlx.core as mx
import mlx.nn as nn

from .adapter import TARGETS, projection_paths

FILENAME = "lokr_weights.safetensors"
FACTOR = 32


class LoKrLinear(nn.Module):
    def __init__(self, base, w1, w2):
        super().__init__()
        self.base = base
        self.lokr_w1 = w1
        self.lokr_w2 = w2
        self.base.freeze()

    def __call__(self, x):
        out = self.base(x)
        a, b = self.lokr_w1, self.lokr_w2
        groups = x.astype(a.dtype).reshape(*x.shape[:-1], a.shape[1], b.shape[1])
        delta = (((groups @ b.T).swapaxes(-1, -2)) @ a.T).swapaxes(-1, -2)
        return out + delta.reshape(out.shape).astype(out.dtype)


def shapes(linear):
    out_dim, in_dim = linear.weight.shape
    if out_dim % FACTOR or in_dim % FACTOR:
        raise ValueError("Fixed LoKr factor must divide both projection dimensions")
    return (FACTOR, FACTOR), (out_dim // FACTOR, in_dim // FACTOR)


def insert(decoder):
    decoder.freeze()
    for parent, name in projection_paths(decoder).values():
        linear = getattr(parent, name)
        a, b = shapes(linear)
        bound = 1 / math.sqrt(a[1])
        block = LoKrLinear(linear, mx.random.uniform(-bound, bound, shape=a),
                             mx.zeros(b, dtype=mx.float32))
        setattr(parent, name, block)
        block.unfreeze(keys=["lokr_w1", "lokr_w2"])


def wire_key(path):
    return "lycoris_" + path.replace(".", "_")


def save(decoder, directory, rank):
    directory.mkdir(parents=True)
    state = {}
    for path, (parent, name) in projection_paths(decoder).items():
        block = getattr(parent, name)
        prefix = wire_key(path)
        state[f"{prefix}.lokr_w1"] = block.lokr_w1
        state[f"{prefix}.lokr_w2"] = block.lokr_w2
        state[f"{prefix}.alpha"] = mx.array(rank, dtype=mx.float32)
    config = {"linear_dim": rank, "linear_alpha": rank, "factor": FACTOR,
              "full_matrix": True, "target_modules": list(TARGETS)}
    mx.save_safetensors(str(directory / FILENAME), state,
                        metadata={"format": "pt", "lokr_config": json.dumps(config)})


def load(decoder, directory):
    weights, meta = mx.load(str(directory / FILENAME), return_metadata=True)
    cfg = json.loads(meta["lokr_config"])
    unsupported = ("decompose_both", "use_tucker", "use_scalar", "weight_decompose",
                   "rs_lora", "unbalanced_factorization", "bypass_mode")
    if (not cfg["full_matrix"] or cfg["factor"] != FACTOR
            or cfg["linear_alpha"] != cfg["linear_dim"]
            or set(cfg["target_modules"]) != set(TARGETS)
            or any(cfg.get(k) for k in unsupported)):
        raise ValueError("Not the supported fixed-factor LoKr format")
    paths = projection_paths(decoder)
    pending, used = [], set()
    for path, (parent, name) in paths.items():
        prefix = wire_key(path)
        keys = [f"{prefix}.{k}" for k in ("lokr_w1", "lokr_w2", "alpha")]
        a, b, alpha = (weights[k] for k in keys)
        base = getattr(parent, name)
        if (a.shape, b.shape) != shapes(base) or alpha.item() != cfg["linear_dim"]:
            raise ValueError(f"Invalid LoKr factors: {path}")
        pending.append((parent, name, base, a, b))
        used.update(keys)
    if used != set(weights):
        raise ValueError("Unexpected LoKr weights")
    for parent, name, base, a, b in pending:
        block = LoKrLinear(base, a.astype(mx.float32), b.astype(mx.float32))
        block.freeze()
        block.eval()
        setattr(parent, name, block)
    return len(paths)
