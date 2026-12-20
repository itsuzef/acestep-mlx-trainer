"""Weight-free checks for adapter formats, resume snapshots and benchmark parsing.

Run from the repository root with the upstream checkout on PYTHONPATH:
    python -m unittest tests/test_offline.py
"""
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np
from mlx.utils import tree_flatten, tree_unflatten

from acestep_mlx import adapter, lokr, resume
from acestep_mlx.train import read_batch

DIM = 64  # Divisible by the fixed LoKr factor.


class Attention(nn.Module):
    def __init__(self):
        super().__init__()
        for name in adapter.TARGETS:
            setattr(self, name, nn.Linear(DIM, DIM, bias=False))


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.self_attn, self.cross_attn = Attention(), Attention()


class Decoder(nn.Module):
    """Same projection paths as the ACE-Step decoder, at toy size."""

    def __init__(self, layers=2):
        super().__init__()
        self.layers = [Block() for _ in range(layers)]

    def __call__(self, x):
        for block in self.layers:
            for attn in (block.self_attn, block.cross_attn):
                x = sum(getattr(attn, name)(x) for name in adapter.TARGETS) / 4
        return x


def twin_decoders():
    mx.random.seed(0)
    first, second = Decoder(), Decoder()
    second.update(first.parameters())
    return first, second


def randomize(model, keys):
    """Replace the named adapter factors with nonzero values so round trips are meaningful."""
    model.update(tree_unflatten([(k, mx.random.normal(v.shape)) for k, v in
                                 tree_flatten(model.trainable_parameters())
                                 if k.rsplit(".", 1)[-1] in keys]))


class AdapterFormats(unittest.TestCase):
    def test_lora_peft_round_trip(self):
        trained, fresh = twin_decoders()
        adapter.insert_trainable(trained, rank=4, alpha=8)
        randomize(trained, {"b"})
        x = mx.random.normal((1, 3, DIM))
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "final"
            adapter.save_adapter(trained, out, Path("acestep-v15-base"), 4, 8)
            config = json.loads((out / "adapter_config.json").read_text())
            weights = mx.load(str(out / "adapter_model.safetensors"))
            self.assertEqual((config["peft_type"], config["r"], config["lora_alpha"]), ("LORA", 4, 8))
            self.assertIn("base_model.model.layers.0.self_attn.q_proj.lora_A.weight", weights)
            self.assertEqual(len(weights), 2 * 2 * 8)
            self.assertEqual(adapter.load_adapter(fresh, out), 2 * 8)
        np.testing.assert_allclose(np.array(fresh(x)), np.array(trained(x)), rtol=1e-5, atol=1e-6)

    def test_lokr_matches_dense_kronecker(self):
        base = nn.Linear(DIM, DIM, bias=False)
        (s1, s2) = lokr.shapes(base)
        w1, w2 = mx.random.normal(s1), mx.random.normal(s2)
        x = mx.random.normal((2, 5, DIM))
        got = lokr.LoKrLinear(base, w1, w2)(x) - base(x)
        dense = np.kron(np.array(w1), np.array(w2))
        np.testing.assert_allclose(np.array(got), np.array(x) @ dense.T, rtol=1e-4, atol=1e-3)

    def test_lokr_round_trip(self):
        trained, fresh = twin_decoders()
        lokr.insert(trained)
        randomize(trained, {"lokr_w2"})
        x = mx.random.normal((1, 3, DIM))
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "final"
            lokr.save(trained, out, 16)
            self.assertEqual(lokr.load(fresh, out), 2 * 8)
        np.testing.assert_allclose(np.array(fresh(x)), np.array(trained(x)), rtol=1e-5, atol=1e-6)


class ResumeSnapshots(unittest.TestCase):
    def test_restore_exact_state_and_reject_identity(self):
        model, other = twin_decoders()
        for m in (model, other):
            adapter.insert_trainable(m, rank=4, alpha=8)
        opt = optim.AdamW(learning_rate=1e-2)
        x = mx.random.normal((1, 3, DIM))
        loss_grad = nn.value_and_grad(model, lambda m: mx.mean(m(x) ** 2))
        for _ in range(2):
            _, grads = loss_grad(model)
            opt.update(model, grads)
        mx.eval(model.parameters(), opt.state)
        with tempfile.TemporaryDirectory() as tmp:
            snap = resume.save(Path(tmp), model, opt, 2, {"run": 1},
                               lambda dest: adapter.save_adapter(model, dest, Path("m"), 4, 8))
            self.assertTrue((snap / "adapter" / "adapter_model.safetensors").is_file())
            restored = optim.AdamW(learning_rate=1e-2)
            with self.assertRaises(ValueError):
                resume.restore(snap, other, restored, {"run": 2})
            self.assertEqual(resume.restore(snap, other, restored, {"run": 1}), 2)
        for (k, v), (_, w) in zip(tree_flatten(model.trainable_parameters()),
                                  tree_flatten(other.trainable_parameters())):
            np.testing.assert_array_equal(np.array(v), np.array(w), err_msg=k)


class Batches(unittest.TestCase):
    def test_read_batch_crops_and_validates(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "x.safetensors"
            mx.save_safetensors(str(path), {"target_latents": mx.zeros((10, 64)),
                                            "context_latents": mx.zeros((10, 128)),
                                            "encoder_hidden_states": mx.zeros((7, 2048))})
            batch = read_batch(path, 4)
            self.assertEqual(batch["target_latents"].shape, (1, 4, 64))
            self.assertEqual(batch["encoder_hidden_states"].shape, (1, 7, 2048))
            mx.save_safetensors(str(path), {"target_latents": mx.zeros((10, 64)),
                                            "context_latents": mx.zeros((9, 128)),
                                            "encoder_hidden_states": mx.zeros((7, 2048))})
            with self.assertRaises(ValueError):
                read_batch(path)


def load_summary():
    path = Path(__file__).resolve().parents[1] / "scripts" / "phase_a_summary.py"
    spec = importlib.util.spec_from_file_location("phase_a_summary", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class BenchmarkSummary(unittest.TestCase):
    def test_occupancy_and_throughput(self):
        summary = load_summary()
        with tempfile.TemporaryDirectory() as tmp:
            logs = Path(tmp)
            batch = logs / "phase-a-t"
            batch.mkdir()
            epochs = "\n".join(json.dumps({"epoch": i, "seconds": 10.0, "peak_mlx_bytes": 5})
                               for i in (1, 2, 3))
            (batch / "base-mlx-1.log").write_text(
                f'{{"startup_seconds": 0.5}}\n{epochs}\n 31.0 real\n 1024  maximum resident set size\n')
            (batch / "base-mlx-1.gpu.log").write_text("2026-01-01T00:00:00Z\n2026-01-01T00:00:02Z\n")
            mps = [{"event": "startup", "seconds": 4.0}, {"event": "end", "wall_s": 60.0},
                   {"event": "memory", "peak_rss_bytes": 9}]
            mps += [{"event": "update", "kind": "epoch", "epoch_time": 20.0}] * 3
            (logs / "n0-train-base-phase-a-t-1.log").write_text(
                "\n".join(map(json.dumps, mps)) + "\n")
            (batch / "base-mps-1.gpu.log").write_text("2026-01-01T00:00:00Z\nother job\n")
            mlx = summary.summarize(logs, "t", "base-mlx-1")
            self.assertEqual((mlx["occupancy"], mlx["steps_per_s"], mlx["peak_rss_bytes"]),
                             ("no overlap sampled", 1.0, 1024))
            mps_row = summary.summarize(logs, "t", "base-mps-1")
            self.assertEqual((mps_row["occupancy"], mps_row["steps_per_s"]), ("shared", 0.5))
            (batch / "base-mps-1.gpu.log").unlink()
            self.assertEqual(summary.summarize(logs, "t", "base-mps-1")["occupancy"], "unknown")


if __name__ == "__main__":
    unittest.main()
