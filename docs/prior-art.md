# Prior art: native MLX adapter training for ACE-Step 1.5

Screened 2026-12-19 using primary repositories, source, issue/PR receipts,
and Hugging Face model cards. “Native MLX training” means the optimization
step computes gradients and updates parameters in MLX on Apple Silicon.
Running PyTorch on MPS, using MLX for inference, and converting or loading an
existing adapter do not qualify.

| Work | Evidence and comparison |
| --- | --- |
| [Side-Step](https://github.com/koda-dernet/Side-Step/tree/fc800935a4b7f13a05103eafb7bacd623d7ed4f7) | ACE-Step 1.5 adapter training toolkit with PyTorch, including LoRA and LoKr. The upstream CLI used as the baseline is a Side-Step derivative. The difference here is the MLX optimizer path, not ACE-Step adapter training itself. |
| [ACE-Step upstream](https://github.com/ACE-Music/ACE-Step-1.5/tree/ca1e85fe9430179831e6bc6be790c332190a3866) | The pinned `acestep.training_v2.cli.train_fixed` runs in PyTorch; our baseline uses Apple MPS. [Issue 619](https://github.com/ACE-Music/ACE-Step-1.5/issues/619) illustrates that initializing MLX inference does not select an MLX trainer. [PR 1344](https://github.com/ACE-Music/ACE-Step-1.5/pull/1344), open and unmerged at the check, proposes BF16 MPS for the API trainer; that is not native MLX. |
| [mlx-tune](https://github.com/ARahim3/mlx-tune/tree/9690fe1fed19c72f0810902b9c188d9a2625eb5b) | Native MLX audio fine-tuning includes TTS, STT and audio understanding; the inspected model list does not document ACE-Step or music diffusion training. “First audio fine-tuning in MLX” is not defensible either. |
| [The Patch](https://huggingface.co/thepatch/acestep-1.5-mlx) | MLX-format decoder and conditioning weights for cold-load generation, covering both 2B and XL variants. The model card documents converted artifacts, not an optimizer loop. |
| [MLX Creator](https://huggingface.co/MLXCreator/MLXCreator-ACEStep-1.5) | The card identifies the ACE-Step artifact as an MLX conversion/repackaging for a local generative media app, based on mlx-community's port. It does not document adapter training. |
| [ddalcu XL Turbo](https://huggingface.co/ddalcu/ACE-Step-1.5-XL-Turbo-MLX-Serve-8bit) | Quantized ACE-Step 1.5 XL Turbo for generation through mlx-serve; this is inference, and XL Turbo is not the XL Base benchmark checkpoint. |
| [Stability AI Stable Audio 3](https://github.com/Stability-AI/stable-audio-3/tree/4007b6f2987bcb760626c2b4ae3e3541753984e9/optimized/mlx) | Official MLX inference **and native text-conditioned audio/music LoRA training**. The [training script](https://github.com/Stability-AI/stable-audio-3/blob/4007b6f2987bcb760626c2b4ae3e3541753984e9/optimized/mlx/scripts/lora_train_mlx.py) computes loss and gradients with `value_and_grad` and calls `optimizer.update`; the file's [commit history](https://github.com/Stability-AI/stable-audio-3/commits/main/optimized/mlx/scripts/lora_train_mlx.py) documents it by July 2026. |
| [sandst1/stable-audio-mlx](https://github.com/sandst1/stable-audio-mlx/tree/554275c77e794b4b4c35c02a2ac59946cddcf237) | MLX Stable Audio Open Small port, sampler and CLI. The inspected README documents generation, not training. This is distinct from Stability's SA3 training release. |
| [MFLUX LoRA training](https://github.com/mflux-community/mflux/pull/462) | Native MLX image-model LoRA training, merged 2026-08-13. Prior art for adapting diffusion-family models in MLX, not ACE-Step or music. |

**Verdict: do not claim “first native MLX training of a text-to-music
model.”** Stability AI already supplies it. The narrower contribution is
an MLX-native ACE-Step 1.5 adapter trainer for Base 2B and XL Base on
Apple Silicon, using exported upstream tensors and targeting upstream
adapter compatibility. Report measured parity and performance separately
from the feature claim. We found no competing native ACE-Step trainer in
the named implementations and the GitHub/Hugging Face search for ACE-Step,
MLX training, and MLX diffusion LoRA. That is not proof of priority;
unindexed, private, or more recent work may exist. Loading existing adapters
is not evidence of a trainer.
