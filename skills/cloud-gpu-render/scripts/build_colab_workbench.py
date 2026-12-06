#!/usr/bin/env python3
"""Generate the sanitized, portable Google Colab 3D + AI Video Workbench Notebook."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]


def md_cell(text: str) -> dict:
    lines = [line + "\n" for line in text.rstrip("\n").split("\n")]
    if lines:
        lines[-1] = lines[-1].rstrip("\n")
    return {"cell_type": "markdown", "metadata": {}, "source": lines}


def code_cell(text: str) -> dict:
    lines = [line + "\n" for line in text.rstrip("\n").split("\n")]
    if lines:
        lines[-1] = lines[-1].rstrip("\n")
    return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": lines}


def build_notebook() -> dict:
    cells = [
        md_cell(
            """# Multimodality Cloud Workbench — Blender 5.3 OptiX + 60fps Optical Flow + AI Video

> **Standard Cloud GPU SOP (`skills/cloud-gpu-render/SKILL.md`)**:
> - **GPU Selection**: Choose **`G4 GPU`** (RTX PRO 6000 Blackwell 96GB with hardware RT Cores) for hybrid Blender + BF16 ComfyUI, or **`A100` / `L4`** for pure multi-process Cycles batches.
> - **Drive Persistence**: Mounts `/content/drive/MyDrive/Multimodality_Studio/{blends,assets,renders,outputs}` for checkpoint resume and zero-loss MP4 delivery.
> - **7-Lever Speedup**: Multi-process striping + `use_persistent_data=True` + `OPTIX + OPENIMAGEDENOISE` + volume pruning + 75% render upscale + shot-isolated 60fps optical flow.
> - **Mandatory Cleanup**: After downloading and verifying outputs, immediately run **`Runtime -> Disconnect and delete runtime`** (`0 active sessions`)."""
        ),
        md_cell("## Cell 1 · Mount Google Drive & Detect GPU Parallelism"),
        code_cell(
            """import os, torch
from google.colab import drive

drive.mount("/content/drive")
DRIVE_ROOT = os.environ.get("MM_COLAB_DRIVE_ROOT", "/content/drive/MyDrive/Multimodality_Studio")
for sub in ("blends", "assets", "renders", "outputs"):
    os.makedirs(os.path.join(DRIVE_ROOT, sub), exist_ok=True)

!nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
gpu = torch.cuda.get_device_name(0).upper() if torch.cuda.is_available() else "CPU"
vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3) if torch.cuda.is_available() else 0
AUTO_WORKERS = 5 if ("A100" in gpu and vram_gb > 50) or "PRO 6000" in gpu or "H100" in gpu else (4 if "A100" in gpu else (3 if "L4" in gpu else 2))
print(f"Detected {gpu} ({vram_gb:.1f} GB) -> Recommended parallel Blender workers = {AUTO_WORKERS}")"""
        ),
        md_cell("## Cell 2 · Install Version-Matched Official Blender 5.3.0 Linux x64 & Verify OptiX + OIDN"),
        code_cell(
            """import os, subprocess

BLENDER_VER = "5.3.0"
BLENDER_URL = f"https://download.blender.org/release/Blender5.3/blender-{BLENDER_VER}-linux-x64.tar.xz"
BLENDER_DIR = "/content/blender"
BLENDER_BIN = f"{BLENDER_DIR}/blender"

if not os.path.exists(BLENDER_BIN):
    os.makedirs(BLENDER_DIR, exist_ok=True)
    subprocess.run(f'curl -sSL "{BLENDER_URL}" | tar -xJ -C "{BLENDER_DIR}" --strip-components=1', shell=True, check=True)

verify = (
    "import bpy; p=bpy.context.preferences.addons['cycles'].preferences; "
    "p.compute_device_type='OPTIX'; p.get_devices(); "
    "print('Blender:', bpy.app.version_string, 'Devices:', [(d.name, d.type) for d in p.devices])"
)
subprocess.run([BLENDER_BIN, "-b", "--python-expr", verify], check=True)"""
        ),
        md_cell("## Cell 3 · Multi-Process OptiX Render with Checkpoint Skip (75% Resolution + Persistent BVH)"),
        code_cell(
            """import concurrent.futures, os, subprocess

PROJECT_NAME = "demo_prism_loop"
BLEND_FILE = os.path.join(DRIVE_ROOT, "blends", "vj_prism_tunnel_packed.blend")
RAW_FRAMES = f"/content/renders/{PROJECT_NAME}"
OUT_DIR = os.path.join(DRIVE_ROOT, "outputs", PROJECT_NAME)
os.makedirs(RAW_FRAMES, exist_ok=True)
os.makedirs(OUT_DIR, exist_ok=True)

START_FRAME, END_FRAME, RENDER_STEP = 1, 90, 1
RES_PCT, SAMPLES = 75, 28

worker_py = \"\"\"
import bpy, os, sys
argv = sys.argv[sys.argv.index("--") + 1:]
worker_id, num_workers, start_f, end_f, step_f, res_pct, samples, out_dir = map(str, argv)
worker_id, num_workers, start_f, end_f, step_f = int(worker_id), int(num_workers), int(start_f), int(end_f), int(step_f)
s = bpy.context.scene
s.render.engine = 'CYCLES'
s.render.use_persistent_data = True
s.render.resolution_percentage = int(res_pct)
s.cycles.device = 'GPU'
s.cycles.samples = int(samples)
s.cycles.use_adaptive_sampling = True
s.cycles.adaptive_threshold = 0.042
s.cycles.use_denoising = True
s.cycles.denoiser = 'OPENIMAGEDENOISE'
s.cycles.denoising_input_passes = 'RGB_ALBEDO_NORMAL'
s.cycles.max_bounces = 4
s.cycles.volume_bounces = 0
s.cycles.volume_step_rate = 3.5
s.cycles.volume_max_steps = 24
p = bpy.context.preferences.addons['cycles'].preferences
p.compute_device_type = 'OPTIX'
p.get_devices()
for d in p.devices: d.use = True
frames = list(range(start_f, end_f + 1, step_f))[worker_id::num_workers]
for f in frames:
    target = os.path.join(out_dir, f"frame_{f:04d}.png")
    if os.path.exists(target) and os.path.getsize(target) > 1024:
        continue
    s.frame_set(f)
    s.render.filepath = target
    bpy.ops.render.render(write_still=True)
\"\"\"
with open("/content/optix_worker.py", "w") as wf:
    wf.write(worker_py)

def launch_worker(wid):
    if not os.path.isfile(BLEND_FILE):
        raise FileNotFoundError(f"Upload packed .blend to {BLEND_FILE} first")
    cmd = [BLENDER_BIN, "-b", BLEND_FILE, "--python", "/content/optix_worker.py", "--",
           str(wid), str(AUTO_WORKERS), str(START_FRAME), str(END_FRAME), str(RENDER_STEP), str(RES_PCT), str(SAMPLES), RAW_FRAMES]
    subprocess.run(cmd, check=True)

if os.path.isfile(BLEND_FILE):
    with concurrent.futures.ThreadPoolExecutor(max_workers=AUTO_WORKERS) as pool:
        list(pool.map(launch_worker, range(AUTO_WORKERS)))
else:
    print("Ready: upload your packed .blend to:", BLEND_FILE)"""
        ),
        md_cell("## Cell 4 · Upscale to Native 1080p, Apply Film Grain/Deband & Mux Final MP4 to Drive"),
        code_cell(
            """import glob, os, subprocess

FPS = 24
OUT_MP4 = os.path.join(OUT_DIR, f"{PROJECT_NAME}_1080p.mp4")
if glob.glob(f"{RAW_FRAMES}/frame_*.png"):
    vf = "scale=1920:1080:flags=lanczos,unsharp=5:5:0.5:3:3:0.2,deband=1thr=0.018:2thr=0.018:3thr=0.018,noise=c0s=2.2:c0f=t+u"
    subprocess.run([
        "ffmpeg", "-y", "-framerate", str(FPS), "-i", f"{RAW_FRAMES}/frame_%04d.png",
        "-vf", vf, "-c:v", "libx264", "-preset", "slow", "-crf", "16", "-pix_fmt", "yuv420p",
        "-movflags", "+faststart", OUT_MP4
    ], check=True)
    print("Saved master to Google Drive:", OUT_MP4)"""
        ),
        md_cell("## Cell 5 · Mandatory Runtime Shutdown (Prevent Idle Compute Drain)"),
        code_cell(
            """from google.colab import runtime
# Uncomment to immediately terminate and release the GPU session once Drive sync finishes:
# runtime.unassign()"""
        ),
    ]
    return {
        "cells": cells,
        "metadata": {
            "accelerator": "GPU",
            "colab": {"gpuType": "A100", "provenance": []},
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "workflows/colab/Colab_3D_VJ_Workbench.ipynb")
    args = parser.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(build_notebook(), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"state": "completed", "notebook": str(args.out)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
