"""Prepare upstream preprocessed .pt tensors as torch-free safetensors."""
import argparse
from pathlib import Path

import torch
from safetensors.torch import save_file

KEYS = ("target_latents", "context_latents", "encoder_hidden_states",
        "attention_mask", "encoder_attention_mask")


def convert(src: Path, dest: Path):
    files = sorted(src.glob("*.pt"))
    if not files:
        raise ValueError(f"No upstream tensors in {src}")
    dest.mkdir(parents=True)
    for path in files:
        item = torch.load(path, map_location="cpu", weights_only=True)
        save_file({k: item[k].contiguous() for k in KEYS},
                  dest / f"{path.stem}.safetensors", metadata={"format": "pt"})
    print(f"Prepared {len(files)} samples", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("dest", type=Path)
    a = p.parse_args()
    convert(a.source, a.dest)
