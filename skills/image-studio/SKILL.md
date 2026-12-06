---
name: image-studio
description: Generate base keyframes from text, perform identity/scene-preserving reference image edits with FLUX.2 Klein 4B, render crisp typography, or upscale to 4K via local ComfyUI or Gemini API CLI.
---

# Image Studio — Keyframes, Consistent Edits & 4K Upscaling

## 1. Routing & Command Matrix

Entrypoint: `python3 skills/image-studio/scripts/render_image.py <subcommand>`

| Goal | Command | Underlying Engine |
| :--- | :--- | :--- |
| Check service, nodes & weights | `doctor` | Loopback ComfyUI (`MM_COMFY_URL`) |
| Fast base keyframe from text | `text --prompt '...' --size 1024x576 --seed 42` | `Z-Image Turbo` (Apache-2.0, BF16, 8 steps) |
| Edit action/style while locking character & room | `edit --input ref.png --prompt '...' --size 1024x576` | `FLUX.2 Klein 4B` (`ReferenceLatent`, 4 steps) |
| Upscale approved keyframe to 4K | `upscale --input img.png --long-edge 3840` | `Real-ESRGAN` + Lanczos exact long-edge |
| Cloud fallback / 4K layout generation | `gemini-api image '...' --aspect-ratio 16:9 --image-size 2K --out out.png` | `gemini-nano-banana-2.1` / `gemini-3-pro-image` |

- Add `--dry-run` to `render_image.py` to inspect the parameterized API graph without submitting to ComfyUI.
- Add `--no-wait` to get a `prompt_id` immediately, then poll via `job <prompt_id> --wait` (prevents duplicate submissions on slow runs).
- For `edit`, `--size WIDTHxHEIGHT` sets the megapixel budget while **preserving the input image's aspect ratio** (aligned to multiples of 16). Example: a 3:2 photo edited at `--size 768x512` then upscaled with `--long-edge 3840` yields exact `3840×2560`.

## 2. FLUX.2 Klein & T2I Prompting Rules (Verified Pitfalls)

1. **Positive-Only Instructions (`cfg=1`)**: `FLUX.2 Klein 4B` and `Z-Image Turbo` zero out negative conditioning (`ConditioningZeroOut`). Never write negative prompts or "no X / without Y" clauses (mentioning an unwanted element triggers associative generation). Describe only what **is** visible.
2. **Explicit Preservation Inventory (`edit`)**: Before calling `edit`, inspect the source image and explicitly list every person count, occluded subject, facial feature, garment, architectural pillar, and sign position to keep unchanged, followed by the exact target delta (e.g., lighting shift, pose surge, or stylistic repaint).
3. **Anchor-Then-Derive for Video Loops (`KF_A → KF_B`)**: Never generate Keyframe A and Keyframe B independently from text—camera perspective and facial structure will drift. Always generate `KF_A` with `text`, verify composition, then feed `KF_A` into `edit` to derive `KF_B` so background geometry stays pixel-consistent.
4. **Hex Palette & Clean Plates**: Specify exact hex codes and coverage ratios when brand/stage consistency matters (e.g., `deep obsidian #08090F (65%), crimson accent #E11D48 (20%), warm brass #D97706 (15%)`). Generate clean text-free plates whenever exact logos or HUD overlays can be composited deterministically in post.

## 3. Post-Generation Verification Checklist

- Read back actual PNG pixel dimensions (`width`, `height` in CLI JSON output).
- Visually inspect hands, eye symmetry, background perspective lines, and any small signage against the source image (`edit` and `4x` upscaling can subtly alter fine text).
