---
name: video-synthesis
description: Generate audio-synced video clips, seamless AB/BA LED loops, pop-out 3D border effects, tail-chained storyboards, and streaming 4K 10-bit masters on Apple Silicon or Linux GPU.
---

# Video Synthesis & 4K Seamless Mastering

## 1. Engine Selection & Hardware Envelope

| Scenario | Recommended Backbone | Resolution / Budget | Key Constraint |
| :--- | :--- | :--- | :--- |
| Synced A/V + First-Last Frame (`FL2VA`) | `MiniMax H3` (`LocalH3MetalVideo`) | `512×288` std / `640×352`–`768×448` HD (`--vram-budget 14`) | Frame count **must** obey `17n + 5` @ 24fps; Community License (non-Apache). |
| Multi-shot third-person continuation | `LocalH3Storyboard` (`tail_frame_chain`) | `384×256`–`512×288`, 1–15 shots | Gapless AAC priming + `ffconcat` mux; preserves completed segments on mid-run failure. |
| Apache-2.0 short T2V / I2V | `Wan 2.2 TI2V-5B` | `288×512` / `512×288`, 25f @ 24fps | **Must use `euler` sampler** on Apple MPS (`UniPC` blows out highlights). |
| Cloud high-FPS / heavy ControlNet | `LTX-2.5 22B` or `Gemini Omni 1.2` | Native 1080p / 48–50fps | Route to `skills/cloud-gpu-render/SKILL.md`. |

## 2. MiniMax H3 Golden Frame & BPM Loop Math

- **Golden `17n + 5` grid (@ 24fps)**: `22` (0.92s), `39` (1.63s), `56` (2.33s), `73` (3.04s), `90` (3.75s), `107` (4.46s), `124` (5.17s), `141` (5.88s).
- **Zero-Drift BPM Alignment**:
  - **128 BPM × 2 bars (8 beats) × 24 fps = exact 90 frames (`17×5 + 5`)** — native zero-resample lock across Blender, H3, and Resolume DJ decks.
  - **150 BPM × 4 bars (16 beats) × 30 fps = exact 192 frames** (12 frames/beat).
- **Three-Block Multimodal Prompt Contract (`FL2VA`)**:
  ```text
  How the reference images align with the target video — <Picture 1> aligns with 0.00 seconds and <Picture 2> aligns with the end.

  integrated_multimodal_description: [Shot 1] <Camera lens/glide + subject motion verbs + lighting evolution + clean frame without text/logos>
  overall_soundscape: <Diegetic foley, acoustics, sub-bass pressure, cloth/environmental sound>
  non_diegetic_music: <Instrumental bed, BPM/groove, "zero vocals, zero speech, zero lyrics">
  ```

## 3. Seamless Loop & Out-of-Frame Pop-Out Laws (Verified Pitfalls)

1. **Never Loop `A → A` Directly**: Feeding identical first and last frames causes minimal motion or exposure jumps. Always generate **`KF_A` (anchor) + `KF_B` (climax via FLUX.2 Klein edit)**, render two clips (`S1: A→B` and `S2: B→A`), drop the 2 duplicate boundary frames (`S2[0]` and `S2[-1]`), and apply short symmetric cosine feathering.
2. **Cyclic Boundary Padding Before Frame Interpolation**: Standard `minterpolate` glitches at frame `0` and frame `N-1` due to missing motion vectors. Pad `[tail_8] + clip + [head_8]`, interpolate to exact rational FPS, then trim back to exact `target_frames`.
3. **Naked-Eye 3D Pop-Out (`Static Border Lock + Delta Release`)**: Diffusion models warp decorative borders during pop-out motion. Lock outer frame pixels to the static keyframe with Gaussian feathering, and release foreground pixels over the border wherever inter-frame delta exceeds threshold.

## 4. Streaming 4K 10-Bit Master CLI (`master_seamless_4k.py`)

Streams frame-by-frame through Apple MPS / CUDA `Real-ESRGAN` (or fast `lanczos` + `deband`) into a single `ffmpeg split` graph—emitting universal **H.264 High (8-bit)** + **H.265 Main10 (`yuv420p10le`, `hvc1`)** masters with equal-power audio wrap-around crossfade:

```bash
python3 skills/video-synthesis/scripts/master_seamless_4k.py \
  --shot1 S1_AB.mp4 --shot2 S2_BA.mp4 \
  --out-dir ./output/master_loop \
  --duration 10.0 --fps 30 --upscale realesrgan \
  --manifest production_manifest.json
```
Add `--upscale lanczos` for fast previewing or `--self-test` to verify the cyclic mastering pipeline offline.
