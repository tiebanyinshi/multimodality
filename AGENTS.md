# Multimodality Harness — Agent Entrypoint

> **Single Source of Truth**: `CLAUDE.md` and `GEMINI.md` symlink here. Keep this file under 80 lines.
> **Principle**: Load ONLY the single `skills/<domain>/SKILL.md` required for the active sub-task.

## 1. Quick Boot & Environment Probe

```bash
cp -n .env.example .env              # Configure local paths once
python3 scripts/doctor.py --json     # Probe ComfyUI, FFmpeg, Blender, MLX, Gemini CLI
```

## 2. Capability Routing Table (Load On-Demand)

| Task / Modality | Target Skill (`SKILL.md`) | Execution Mode |
| :--- | :--- | :--- |
| ComfyUI setup, model quant/license check, memory `/free`, A/B compare | `skills/local-comfy-infra/SKILL.md` | Local Loopback (`127.0.0.1:8188`) |
| Text-to-image, consistent reference edit (FLUX.2 Klein), CN poster, 4K upscale | `skills/image-studio/SKILL.md` | Local CLI (`render_image.py`) / Gemini CLI |
| Synced A/V video (MiniMax H3 `17n+5`), AB/BA seamless loop, 4K 10-bit master | `skills/video-synthesis/SKILL.md` | Local Metal H3 / Wan 2.2 + MPS Post |
| Expressive CN/EN TTS (`Qwen3-TTS`), exact-duration pacing, SRT/ASS subtitles | `skills/voice-tts-subs/SKILL.md` | Local Apple MLX (`mlx-audio`) / Gemini TTS |
| Club/EDM generation (`ACE-Step 1.5`), zero-copyright procedural BGM, sidechain ducking | `skills/music-scoring/SKILL.md` | ComfyUI / Node+SciPy Synth / Lyria 3.5 |
| `Hunyuan3D-2.1` body+2K head graft, capsule rig, audio-FFT stage, 4-screen LED | `skills/3d-blender-vj/SKILL.md` | Local Blender 5.3 Assembly + Python `bpy` |
| Heavy raytracing (OptiX 7-lever speedup, 60fps flow) or cloud video batching | `skills/cloud-gpu-render/SKILL.md` | Colab Pro+ (G4 96GB / A100) / Gemini Omni |
| Code-driven typography, brand motion graphics, deterministic HTML/SVG video | `skills/programmatic-motion/SKILL.md` | OpenMotion (`HyperFrames` + `GSAP`) |

For multi-stage productions (e.g., 4K LED loops, timed voiceover courses, 11-step 3D MVs), read `playbooks/` after checking the relevant skills.

## 3. Repository Layout

- `skills/<domain>/`: Concise operational contracts (`<120` lines), CLI tools (`scripts/`), and verified pitfalls.
- `workflows/`: Sanitized, parameterized templates (`comfyui/`, `colab/`, `blender/`, `openmotion/`).
- `nodes/`: Custom local ComfyUI nodes (`local_h3_metal`, `local_h3_storyboard`) and macOS patches.
- `schemas/production_manifest.schema.json`: Mandatory JSON handoff contract across pipeline stages.
- `scripts/validate_media.py`: Automated QA gate (codec, exact duration, loop seam RMSE, 3x3 contact sheet).
- `evals/`: Fixed smoke benchmark suite (`benchmark_tasks.yaml`) and A/B harness log (`changelog.md`).

## 4. Non-Negotiable Guardrails

1. **Public Repo Hygiene**: NEVER commit `.env`, API keys, private photos/footage, `.blend`/`.mp4`/`.wav` binaries, or model weights, and NEVER hardcode personal machine paths (always read env vars with sensible defaults).
2. **Deterministic CLI & Manifest Handoff**: Execute media steps via parameterized CLI scripts (`--seed`, `--dry-run`) and pass state through `production_manifest.json`—do not rely on prose memory across stages.
3. **4-State QA Gate**: Track deliverables strictly across four states: `ui_openable` → `backend_validated` → `rendered` (passed `validate_media.py`) → `publish_ready` (human visual/audio sign-off + license check).
4. **License & IP Discipline**: Verify model license tier before commercial output (`Apache-2.0` green vs. `MiniMax-H3` / `Hunyuan` / `LTX-2.5` community/territory terms). Zero watermark or third-party IP mimicry.
5. **Compute Safety**: Wait for local ComfyUI queue idle before `/free` unloading; disconnect Colab runtimes (`0 active sessions`) immediately after cloud rendering.
