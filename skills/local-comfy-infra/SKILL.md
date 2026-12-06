---
name: local-comfy-infra
description: Deploy, inspect, memory-manage, and A/B benchmark a local ComfyUI service on Apple Silicon (32GB Unified Memory) or Linux GPU, including model quantization selection and commercial license auditing.
---

# Local ComfyUI Infrastructure & Model Governance

## 1. Service Contract

- Loopback endpoint: `MM_COMFY_URL` (default `http://127.0.0.1:8188`). Bind to `127.0.0.1` only; expose remotely only behind authenticated Cloudflare Access tunnels.
- External storage mapping: mount heavy model directories (`diffusion_models`, `unet`, `text_encoders`, `vae`, `loras`, `upscale_models`) via `extra_model_paths.yaml` so weights never fill the OS boot volume.
- Check live readiness before queuing jobs:
  ```bash
  python3 scripts/doctor.py --json
  ```

## 2. Apple Silicon (M-Series 32GB) Verified Quantization & License Matrix

| Model | Role | License Tier | Verified Local Strategy & Pitfalls |
| :--- | :--- | :--- | :--- |
| `Z-Image Turbo` | Fast base T2I | **Apache-2.0** (Green) | Official BF16 (`z_image_turbo_bf16`), 8–9 steps, `res_multistep` + AuraFlow `shift=3`. |
| `FLUX.2 Klein 4B` | Reference image edit | **Apache-2.0** (Green) | Official BF16 (`flux-2-klein-4b`) + `qwen_3_4b` (`flux2`) + `flux2-vae`, 4 steps `euler`, `cfg=1`. Do **not** confuse with FLUX.3/dev non-Apache licenses. |
| `Qwen-Image 2512` | CN text & poster T2I | **Apache-2.0** (Green) | **Pitfall**: Native `fp8_e4m3fn` crashes on Apple M-series MPS. Use Unsloth `Q4_K_S` GGUF (`UnetLoaderGGUF`) + 4-step Lightning LoRA. |
| `Qwen-Image-Edit 2511` | CN instruction edit | **Apache-2.0** (Green) | Use `Q4_K_S` GGUF (`qwen-image-edit-2511-Q4_K_S.gguf`) for daily 32GB runs. (`Qwen-Image 2.1` is Research License only). |
| `MOSS-Image-SFT` | CN typography T2I | **Apache-2.0** base | Keep encoder (`qwen3.5_9b_int8_convrot`) on `cpu` when 32GB memory is tight; verify third-party LoRA licenses separately. |
| `Wan 2.2 TI2V-5B` | Lightweight T2V/I2V | **Apache-2.0** (Green) | **Pitfall**: Official `UniPC` causes 3rd-order numerical overexposure/smearing on Apple MPS. **Always lock `sampler_name="euler"`**. |
| `MiniMax H3` | Synced A/V video | **Community** (Yellow) | Compile `mmh3` Metal runtime (`--vram-budget 14`) + `qwen3vl_32b_int8`. Non-Apache; enforce territory & commercial terms. |
| `HunyuanVideo 1.5` | 480p video | **Community** (Yellow) | Use 480p T2V `Q4_K_M` GGUF on 32GB unified memory; strict territory terms apply. |
| `LTX-2.5 22B` | Audio-driven HD video | **Community** (Yellow) | Free commercial under \$10M annual revenue; requires gated HF agreement. Recommended on Colab 96GB GPU rather than 32GB local. |

## 3. Queue Hygiene & Safe Memory Release

- **Never** kill an active queue or overwrite shared input filenames. Upload inputs under content-addressed SHA-256 names or isolated subfolders.
- Before switching heavy model families (e.g., Qwen/MOSS ↔ MiniMax H3) on 32GB unified memory, wait for `/queue` to drain, then POST `{"unload_models": true, "free_memory": true}` to `/free`.

## 4. Deterministic Side-by-Side Model A/B Runner

Run two branches of a comparison API graph sequentially (freeing memory between branches) with locked seed and shared prompt:

```bash
python3 skills/local-comfy-infra/scripts/comfy_ab_compare.py \
  --graph workflows/comfyui/image/ab_moss_vs_qwen21.json \
  --prompt "Minimalist ivory poster with a single blooming red camellia and crisp Chinese title" \
  --seed 74465
```
Add `--dry-run` to validate graph splitting offline without contacting ComfyUI.
