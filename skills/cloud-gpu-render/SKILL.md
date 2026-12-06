---
name: cloud-gpu-render
description: Offload heavy 3D Cycles raytracing, Hunyuan3D-2.1 PBR reconstruction, BF16 video diffusion (MiniMax-H3 ControlNet / LTX-2.5 50fps), and batch Gemini Omni 1.2 video rendering to cloud GPUs.
---

# Cloud GPU Rendering — Colab Pro+ (G4 / A100) & Gemini Omni

## 1. Cloud Compute Channel Selection

| Workload | Target Channel | Why |
| :--- | :--- | :--- |
| Blender 5.3 heavy raytracing + ComfyUI 96GB BF16 (`H3 ControlNet 2.0`, `LTX-2.5`, `ACE-Step`) | **Colab `G4 GPU`** (RTX PRO 6000 Blackwell 96GB) | Dedicated 4th-gen **hardware RT Cores** (absent on A100/H100) + 96GB GDDR7 VRAM at ~7–9 compute units/hr. |
| Pure multi-process Cycles batch + CUDA optical-flow 60fps mastering | **Colab `A100` (40/80GB)** or **`L4` (24GB)** | High memory bandwidth; run **4–6 parallel workers on A100** or **3 workers on L4**. |
| Third-person CG shot transitions / 9:16 1080p cloud video generation | **Gemini `gemini-omni-1.2-flash`** (`v1beta`) | Zero infra setup; supports first/last frame conditioning and async batching via `run_omni_batch.py`. |

> **Privacy Boundary**: Upload only self-contained `.blend` files (`pack_all`) or approved synthetic CG keyframes to cloud endpoints—never upload unconsented private/employee photos or raw venue surveillance footage.

## 2. Seven Multiplicative Speedup Levers for Colab Blender Cycles

Standardized inside `workflows/colab/Colab_3D_VJ_Workbench.ipynb`:
1. **Multi-Process Frame Striping + Persistent BVH (`2–3.5×`)**: Spawn 3–5 parallel Blender workers across frame slices with `scene.render.use_persistent_data = True`.
2. **`OPTIX` + `OPENIMAGEDENOISE (RGB_ALBEDO_NORMAL)`**: Colab containers often lack OptiX denoiser shared libs; pairing OptiX raytracing with OIDN avoids crashes and preserves crisp PBR detail.
3. **Volume & Bounce Pruning (`1.8–2.5×`)**: `max_bounces=4`, `diffuse=2`, `glossy=2`, `volume_bounces=0`, `volume_step_rate=3.5`, `volume_max_steps=24`.
4. **Adaptive Sampling (`1.7×`)**: `use_adaptive_sampling=True`, `samples=24–32`, `adaptive_threshold=0.042`.
5. **75% Raytrace + Native 1080p Post (`1.75×`)**: Render Cycles at `1440×810`, Lanczos + light unsharp back to `1920×1080`, then apply CUDA fp16 halation, micro chromatic aberration, and 35mm grain at full 1080p.
6. **Shot-Isolated 30fps → 60fps Optical Flow (`2.0×`)**: Render `RENDER_STEP=2` (always including exact shot start/end frames) and interpolate **strictly inside each shot boundary** so hard cuts have zero cross-shot ghosting.
7. **Google Drive Checkpoint Resume & Mandatory Teardown**: Keep intermediate PNGs on `/content/` fast SSD or Drive `renders/` with existing-frame skip; once final MP4 is verified on Drive, **immediately run `Runtime -> Disconnect and delete runtime` (`0 active sessions`)**.

## 3. Colab `Hunyuan3D-2.1` 4-Point Survival Patch

1. Pin `transformers==4.46.3 diffusers==0.31.0 huggingface-hub==0.30.2` (avoids `transformers 5.x` breakage).
2. Free Stage 1 shape VRAM (`del shape_pipe; gc.collect(); torch.cuda.empty_cache()`) before loading Stage 2 21GB texture pipeline.
3. Bypass `bpy` / `basicsr` compilation by stubbing `sys.modules["bpy"] = types.ModuleType("bpy")`, exporting `.obj + 2K PNG` (`save_glb=False`), and loading `RealESRGAN_x4plus.pth` via pure-Python `spandrel`.
4. Patch `trimesh.Trimesh.simplify_quadric_decimation` when positional integer `> 1` is passed (`face_count=int(arg)`).

## 4. Cloud Tools & Quick Commands

```bash
# Regenerate or customize the Colab GPU Workbench Notebook
python3 skills/cloud-gpu-render/scripts/build_colab_workbench.py --out workflows/colab/Colab_3D_VJ_Workbench.ipynb

# Single clip via Gemini API CLI (explicitly pass -m gemini-omni-1.2-flash)
gemini-api video "Smooth third-person tracking shot down a neon corridor" -m gemini-omni-1.2-flash -i kf_start.png --aspect-ratio 9:16 --out shot01.mp4

# Batch first/last-frame cloud jobs via v1beta SDK wrapper (supports --dry-run)
python3 skills/cloud-gpu-render/scripts/run_omni_batch.py --jobs jobs.json --dry-run
```
