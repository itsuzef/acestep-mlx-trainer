"""Load a trained artifact through upstream PyTorch and native MLX inference."""
import argparse
import gc
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np


def report(backend, baseline, repeat, adapted):
    assert baseline.shape == adapted.shape and np.isfinite(baseline).all()
    assert np.isfinite(adapted).all() and np.isfinite(repeat).all()
    jitter = np.max(np.abs(baseline - repeat)).item()
    change = np.max(np.abs(baseline - adapted)).item()
    rmse = np.sqrt(np.mean((baseline - adapted)**2)).item()
    print(json.dumps({"runtime": backend, "repeat_max_abs": jitter,
                      "adapter_max_abs": change, "adapter_rmse": rmse}), flush=True)
    assert change > max(1e-5, 10 * jitter), "No detectable adapter effect"


def torch_roundtrip(checkpoint, fixture, adapter):
    import torch
    from safetensors.torch import load_file
    from acestep.handler import AceStepHandler
    from acestep.training_v2.model_loader import load_decoder_for_training

    cap_gib = 24 if "xl-base" in checkpoint.name else 14
    torch.mps.set_per_process_memory_fraction(cap_gib * (1 << 30) /
                                              torch.mps.recommended_max_memory())
    handler = AceStepHandler()
    handler.device = "mps"
    handler.model = load_decoder_for_training(checkpoint.parent, checkpoint.name,
                                              handler.device, "fp32")
    handler.config = handler.model.config
    b = load_file(str(fixture))
    condition = tuple(b[k][None].float().to("mps") for k in ("encoder_hidden_states",
                      "encoder_attention_mask", "context_latents"))
    cond, mask, context_full = condition
    context = context_full[:, :259]
    seed = torch.Generator().manual_seed(42)
    shape = (context.shape[0], context.shape[1], 64)
    noise = torch.randn(shape, generator=seed).to("mps")
    src = torch.zeros_like(noise)

    @torch.no_grad()
    def generate():
        # Inject the same deterministic cached conditioning and initial noise
        # at the upstream generation boundary; leave its diffusion loop intact.
        with patch.object(handler.model, "prepare_condition", return_value=(cond, mask, context)), \
             patch.object(handler.model, "prepare_noise", return_value=noise.clone()):
            out = handler.model.generate_audio(
                text_hidden_states=None, text_attention_mask=None,
                lyric_hidden_states=None, lyric_attention_mask=None,
                refer_audio_acoustic_hidden_states_packed=None, refer_audio_order_mask=None,
                src_latents=src, chunk_masks=None, is_covers=None, infer_steps=4,
                seed=42, diffusion_guidance_sale=1., use_progress_bar=False,
            )
        return out["target_latents"].cpu().numpy()

    base, repeat = generate(), generate()
    result = handler.load_lora(str(adapter))
    if not result.startswith("✅"):
        raise RuntimeError(result)
    lokr = (adapter / "lokr_weights.safetensors").is_file()
    declared = load_file(str(adapter / ("lokr_weights.safetensors" if lokr
                                       else "adapter_model.safetensors")))
    if lokr:
        loaded = handler.model.decoder._lycoris_net.state_dict()
    else:
        from peft import get_peft_model_state_dict
        loaded = get_peft_model_state_dict(handler.model.decoder, adapter_name=adapter.name)
    assert set(declared) <= set(loaded), set(declared) - set(loaded)
    extra = set(loaded) - set(declared)
    if lokr:
        modules = {k.rsplit(".", 1)[0] for k in extra}
        for prefix in modules:
            assert f"{prefix}.lokr_w2" in extra
            assert torch.count_nonzero(loaded[f"{prefix}.lokr_w2"]).item() == 0
        print(f"Checked {len(modules)} extra LyCORIS modules are no-ops", flush=True)
    else:
        assert not extra
    for k, value in declared.items():
        torch.testing.assert_close(loaded[k].detach().cpu(), value, atol=0, rtol=0)
    print(f"Upstream PyTorch loaded {len(declared)} exact adapter tensors", flush=True)
    report("pytorch_mps", base, repeat, generate())


def mlx_roundtrip(checkpoint, fixture, adapter):
    from acestep.models.mlx.dit_generate import mlx_generate_diffusion
    from acestep_mlx.adapter import load_adapter
    from acestep_mlx.train import read_batch, set_metal_limits
    from acestep_mlx.training import load_decoder

    set_metal_limits(24 if "xl-base" in checkpoint.name else 14)
    model = load_decoder(checkpoint)
    model.eval()
    b = read_batch(fixture, 259)

    def generate():
        out = mlx_generate_diffusion(model, np.array(b["encoder_hidden_states"]),
                                     np.array(b["context_latents"]), b["target_latents"].shape,
                                     seed=42, infer_steps=4, shift=1, disable_tqdm=True,
                                     dcw_enabled=False)
        return out["target_latents"]

    base, repeat = generate(), generate()
    if (adapter / "lokr_weights.safetensors").is_file():
        from acestep_mlx.lokr import load
        count = load(model, adapter)
    else:
        count = load_adapter(model, adapter)
    assert count == len(model.layers) * 8
    print(f"Native MLX loaded {count} projections", flush=True)
    report("mlx_metal", base, repeat, generate())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("checkpoint", "fixture", "adapter"):
        p.add_argument(name, type=Path)
    a = p.parse_args()
    torch_roundtrip(a.checkpoint, a.fixture, a.adapter)
    gc.collect()
    import torch
    torch.mps.empty_cache()
    mlx_roundtrip(a.checkpoint, a.fixture, a.adapter)
