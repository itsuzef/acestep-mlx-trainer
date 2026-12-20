"""Train Base 2B or XL LoRA with MLX only, from exported upstream preprocessing."""
import argparse
import json
import math
import os
from pathlib import Path
import random
import time

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim

from .adapter import insert_trainable, save_adapter
from . import lokr, resume
from .training import checkpoint_tensors, flow_loss, load_decoder


def read_batch(path, max_frames=None):
    data = mx.load(str(path))
    output = {}
    for key in ("target_latents", "context_latents", "encoder_hidden_states"):
        x = data[key]
        expected = {"target_latents": 64, "context_latents": 128,
                    "encoder_hidden_states": 2048}[key]
        if x.ndim != 2 or x.shape[-1] != expected or x.shape[0] == 0:
            raise ValueError(f"Unexpected {key} shape: {x.shape}")
        if key != "encoder_hidden_states":
            x = x[:max_frames]
        output[key] = x[None].astype(mx.float32)
    if output["target_latents"].shape[:2] != output["context_latents"].shape[:2]:
        raise ValueError("Latent and context lengths differ")
    return output


def set_metal_limits(gib):
    if not mx.metal.is_available():
        raise RuntimeError("MLX Metal is required")
    mx.set_default_device(mx.gpu)
    mx.set_memory_limit(int(gib * (1 << 30)))
    mx.set_cache_limit(1 << 30)


def train(a):
    set_metal_limits(a.memory_gib)
    mx.random.seed(a.seed)
    files = sorted(a.data.glob("*.safetensors"))
    if not files:
        raise ValueError(f"No .safetensors in {a.data}")
    if a.output.exists() and a.resume is None:
        raise FileExistsError(a.output)
    cfg = json.loads((a.checkpoint / "config.json").read_text())
    mu, sigma = cfg["timestep_mu"], cfg["timestep_sigma"]
    null = dict(checkpoint_tensors(a.checkpoint, lambda k: k == "null_condition_emb"))[
        "null_condition_emb"].astype(mx.float32)
    mx.eval(null)
    model = load_decoder(a.checkpoint)
    if a.adapter == "lokr":
        lokr.insert(model)
        save = lambda dest: lokr.save(model, dest, a.rank)
    else:
        insert_trainable(model, a.rank, a.alpha)
        save = lambda dest: save_adapter(model, dest, a.checkpoint, a.rank, a.alpha)
    model.train()
    optimizer = optim.AdamW(learning_rate=a.lr, weight_decay=.01, bias_correction=True)
    loss_and_grad = nn.value_and_grad(model, flow_loss)
    if a.steps is not None:
        return train_resumable(a, files, model, optimizer, loss_and_grad, null, mu, sigma, save)
    step = 0
    for epoch in range(1, a.epochs + 1):
        start = time.monotonic()
        if epoch == 1 and "ACE_BENCH_START" in os.environ:
            print(json.dumps({"startup_seconds": start - float(os.environ["ACE_BENCH_START"])}),
                  flush=True)
        losses = []
        order = mx.random.permutation(len(files)).tolist()
        for index in order:
            batch = read_batch(files[index], a.max_frames)
            clean = batch["target_latents"]
            cond = batch["encoder_hidden_states"]
            drop = mx.random.uniform(shape=(clean.shape[0], 1, 1)) < a.cfg_dropout
            batch["encoder_hidden_states"] = mx.where(drop, null, cond)
            noise = mx.random.normal(clean.shape)
            # Upstream samples two logit-normals and takes the larger, then r=t.
            timestep = mx.max(mx.sigmoid(mx.random.normal((2, clean.shape[0])) * sigma + mu), axis=0)
            loss, grads = loss_and_grad(model, batch, noise, timestep)
            grads, norm = optim.clip_grad_norm(grads, max_norm=1.0)
            loss_scalar, norm_scalar = loss.item(), norm.item()
            if not all(map(math.isfinite, (loss_scalar, norm_scalar))):
                raise RuntimeError(f"Nonfinite loss or gradient at step {step + 1}")
            optimizer.update(model, grads)
            mx.eval(model.trainable_parameters(), optimizer.state)
            step += 1
            losses.append(loss_scalar)
            print(json.dumps({"step": step, "loss": loss_scalar, "grad_norm": norm_scalar}), flush=True)
        duration = time.monotonic() - start
        save(a.output / f"epoch-{epoch}")
        print(json.dumps({"epoch": epoch, "steps": step, "seconds": duration,
                          "mean_loss": sum(losses)/len(losses),
                          "peak_mlx_bytes": mx.get_peak_memory()}), flush=True)
    save(a.output / "final")


def train_resumable(a, files, model, optimizer, objective, null, mu, sigma, export):
    identity = resume.signature(a, files)
    a.output.mkdir(parents=True, exist_ok=True)
    step = resume.restore(a.resume, model, optimizer, identity) if a.resume else 0
    existing = sorted(a.output.glob("step-*"))
    if existing and (a.resume is None or existing[-1].resolve() != a.resume.resolve()):
        raise ValueError("Resume only from the latest completed checkpoint in this run")
    if step >= a.steps:
        raise ValueError("This checkpoint already reached the requested total")
    order, epoch = None, -1
    started = time.monotonic()
    while step < a.steps:
        epoch_now, pos = divmod(step, len(files))
        if epoch_now != epoch:
            epoch = epoch_now
            order = list(range(len(files)))
            random.Random((a.seed << 32) ^ epoch).shuffle(order)
        begin = time.monotonic()
        batch = read_batch(files[order[pos]], a.max_frames)
        x = batch["target_latents"]
        rk = mx.random.key((a.seed << 32) ^ step)
        k_cfg, k_noise, k_time = mx.random.split(rk, 3)
        batch["encoder_hidden_states"] = mx.where(
            mx.random.uniform(shape=(1, 1, 1), key=k_cfg) < a.cfg_dropout,
            null, batch["encoder_hidden_states"],
        )
        noise = mx.random.normal(x.shape, key=k_noise)
        t = mx.max(mx.sigmoid(mx.random.normal((2, 1), key=k_time) * sigma + mu), axis=0)
        loss, grads = objective(model, batch, noise, t)
        grads, norm = optim.clip_grad_norm(grads, max_norm=1.0)
        loss, norm = loss.item(), norm.item()
        if not all(map(math.isfinite, (loss, norm))):
            raise RuntimeError(f"Nonfinite loss or gradient at step {step+1}")
        optimizer.update(model, grads)
        mx.eval(model.trainable_parameters(), optimizer.state)
        step += 1
        print(json.dumps(dict(step=step, loss=loss, grad_norm=norm,
                              seconds=time.monotonic()-begin, peak_mlx_bytes=mx.get_peak_memory())),
              flush=True)
        expired = time.monotonic() - started >= a.chunk_seconds
        if step % a.save_every == 0 or step == a.steps or expired:
            snap = resume.save(a.output, model, optimizer, step, identity, export)
            print(json.dumps(dict(checkpoint=str(snap), step=step)), flush=True)
        if expired:
            break


def add_arguments(p):
    for key in ("checkpoint", "data", "output"):
        p.add_argument(key, type=Path)
    p.add_argument("--adapter", choices=["lora", "lokr"], default="lora")
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--max-frames", type=int)
    p.add_argument("--rank", type=int, default=16)
    p.add_argument("--alpha", type=int, default=32)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--cfg-dropout", type=float, default=.15)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--memory-gib", type=float, default=14.)
    p.add_argument("--steps", type=int, help="Absolute global optimizer step target")
    p.add_argument("--resume", type=Path, help="Resume from a completed step directory")
    p.add_argument("--save-every", type=int, default=100)
    p.add_argument("--chunk-seconds", type=float, default=5400)


def run_from_args(p, a):
    if a.steps is not None and (a.steps < 1 or a.save_every < 1
            or not 0 < a.chunk_seconds <= 6000 or a.seed < 0 or a.adapter != "lora"
            or not (a.checkpoint / "model.safetensors").is_file()):
        p.error("Resumable mode requires single-file LoRA and bounded positive steps/chunk limits")
    if a.resume is not None and a.steps is None:
        p.error("--resume requires --steps")
    if min(a.epochs, a.rank, a.alpha, a.lr, a.memory_gib) <= 0 or not 0 <= a.cfg_dropout <= 1:
        p.error("epochs, rank, alpha, lr, memory-gib must be positive and CFG dropout in [0,1]")
    if a.max_frames is not None and a.max_frames <= 0:
        p.error("max-frames must be positive")
    train(a)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    add_arguments(p)
    run_from_args(p, p.parse_args())


if __name__ == "__main__":
    main()
