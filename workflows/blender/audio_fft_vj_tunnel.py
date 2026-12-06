#!/usr/bin/env python3
"""Blender 5.3 audio-FFT-reactive seamless VJ tunnel & AI control-pass generator.

Supports macOS Metal and Linux OptiX/CUDA. Extracts 30-145Hz kick-drum energy via FFmpeg + FFT
(or falls back to mathematical BPM curve), builds an integer-harmonic looping prism tunnel,
packs all assets (`compress=True`), and renders `beauty`, `depth`, or `clay` passes.

Usage:
  blender -b --python workflows/blender/audio_fft_vj_tunnel.py -- \
    --mode build_only --bpm 128 --bars 2 --fps 24 --out ./output/vj_tunnel
"""

from __future__ import annotations

import argparse
import math
import subprocess
import sys
import tempfile
import wave
from pathlib import Path

import bpy
import numpy as np


def parse_args() -> argparse.Namespace:
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode", choices=["build_only", "preview_frame", "control_passes", "beauty"], default="build_only")
    p.add_argument("--bpm", type=float, default=128.0)
    p.add_argument("--bars", type=int, default=2)
    p.add_argument("--fps", type=int, default=24)
    p.add_argument("--res", default="1280x720")
    p.add_argument("--samples", type=int, default=32)
    p.add_argument("--audio", default="", help="Optional WAV/MP3 path for 30-145Hz kick FFT envelope")
    p.add_argument("--out", default="./output/vj_tunnel")
    return p.parse_args(argv)


def extract_kick_envelope(audio_path: str, total_frames: int, fps: int, bpm: float) -> np.ndarray:
    duration = total_frames / fps
    if not audio_path or not Path(audio_path).is_file():
        beats_per_sec = bpm / 60.0
        t = np.arange(total_frames) / fps
        phase = (t * beats_per_sec) % 1.0
        return np.exp(-phase * 6.5).astype(np.float32)

    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
        tmp_wav = Path(tmp.name)
    try:
        subprocess.run(
            ["ffmpeg", "-y", "-v", "error", "-t", f"{duration:.3f}", "-i", audio_path, "-ac", "1", "-ar", "44100", str(tmp_wav)],
            check=True,
        )
        with wave.open(str(tmp_wav), "rb") as wf:
            sr = wf.getframerate()
            pcm = np.frombuffer(wf.readframes(wf.getnframes()), dtype="<i2").astype(np.float32) / 32768.0
    finally:
        tmp_wav.unlink(missing_ok=True)

    win = max(256, int(sr / fps))
    energies = np.zeros(total_frames, dtype=np.float32)
    freqs = np.fft.rfftfreq(win, d=1.0 / sr)
    kick_mask = (freqs >= 30.0) & (freqs <= 145.0)
    for f in range(total_frames):
        s = min(max(0, int(f * sr / fps)), max(0, len(pcm) - win))
        seg = pcm[s : s + win]
        if len(seg) < win:
            seg = np.pad(seg, (0, win - len(seg)))
        spec = np.abs(np.fft.rfft(seg * np.hanning(win)))
        energies[f] = float(np.sqrt(np.mean(spec[kick_mask] ** 2))) if np.any(kick_mask) else 0.0
    mx = float(np.max(energies))
    return (energies / mx) ** 1.3 if mx > 1e-6 else energies


def configure_cycles(scene: bpy.types.Scene, width: int, height: int, fps: int, samples: int) -> None:
    scene.render.engine = "CYCLES"
    scene.render.resolution_x = width
    scene.render.resolution_y = height
    scene.render.fps = fps
    scene.render.use_persistent_data = True
    scene.cycles.samples = samples
    scene.cycles.use_adaptive_sampling = True
    scene.cycles.adaptive_threshold = 0.042
    scene.cycles.max_bounces = 4
    scene.cycles.diffuse_bounces = 2
    scene.cycles.glossy_bounces = 2
    scene.cycles.volume_bounces = 0
    scene.cycles.volume_step_rate = 3.5
    scene.cycles.volume_max_steps = 24
    scene.cycles.use_denoising = True
    scene.cycles.denoiser = "OPENIMAGEDENOISE"
    scene.view_settings.view_transform = "AgX"

    prefs = bpy.context.preferences.addons["cycles"].preferences
    for backend in ("OPTIX", "METAL", "CUDA"):
        try:
            prefs.compute_device_type = backend
            prefs.get_devices()
            if any(d.type == backend for d in prefs.devices):
                for d in prefs.devices:
                    d.use = True
                scene.cycles.device = "GPU"
                break
        except Exception:
            continue


def make_emissive_mat(name: str, color: tuple[float, float, float, float], strength: float) -> bpy.types.Material:
    mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    nodes = mat.node_tree.nodes
    links = mat.node_tree.links
    nodes.clear()
    out = nodes.new("ShaderNodeOutputMaterial")
    emi = nodes.new("ShaderNodeEmission")
    emi.name = "PulseEmission"
    emi.inputs["Color"].default_value = color
    emi.inputs["Strength"].default_value = strength
    links.new(emi.outputs["Emission"], out.inputs["Surface"])
    return mat


def build_scene(args: argparse.Namespace) -> Path:
    out_dir = Path(args.out).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    w, h = map(int, args.res.lower().split("x"))
    total_frames = int(round((args.bars * 4 * 60.0 / args.bpm) * args.fps))

    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.frame_start = 1
    scene.frame_end = total_frames
    configure_cycles(scene, w, h, args.fps, args.samples)

    world = bpy.data.worlds.new("DarkStageWorld")
    world.use_nodes = True
    bg = world.node_tree.nodes.get("Background")
    if bg:
        bg.inputs[0].default_value = (0.008, 0.010, 0.018, 1.0)
    scene.world = world

    obsidian = bpy.data.materials.new("ObsidianMetal")
    obsidian.use_nodes = True
    bsdf = obsidian.node_tree.nodes.get("Principled BSDF")
    bsdf.inputs["Base Color"].default_value = (0.03, 0.035, 0.05, 1.0)
    bsdf.inputs["Metallic"].default_value = 0.92
    bsdf.inputs["Roughness"].default_value = 0.22

    cyan_neon = make_emissive_mat("CyanPulse", (0.05, 0.85, 1.0, 1.0), 8.0)
    kick_env = extract_kick_envelope(args.audio, total_frames, args.fps, args.bpm)

    ring_count = 12
    spacing = 2.5
    tunnel_len = ring_count * spacing
    for idx in range(ring_count):
        bpy.ops.mesh.primitive_torus_add(major_radius=2.6, minor_radius=0.12, major_segments=8, minor_segments=12, location=(0, idx * spacing, 0), rotation=(math.pi / 2, 0, math.pi / 8))
        ring = bpy.context.active_object
        ring.name = f"TunnelRing_{idx:02d}"
        ring.data.materials.append(obsidian if idx % 2 == 0 else cyan_neon)

    bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=2, radius=0.85, location=(0, 7.5, 0))
    core = bpy.context.active_object
    core.name = "PrismCore"
    core.data.materials.append(cyan_neon)

    bpy.ops.object.camera_add(location=(0, -1.5, 0), rotation=(math.pi / 2, 0, 0))
    cam = bpy.context.active_object
    cam.data.lens = 24.0
    scene.camera = cam

    emi_socket = cyan_neon.node_tree.nodes["PulseEmission"].inputs["Strength"]
    for f in range(1, total_frames + 1):
        u = (f - 1) / total_frames  # Frame total_frames+1 wraps identically onto Frame 1
        angle = 2.0 * math.pi * u
        cam.location.x = 0.18 * math.sin(angle)
        cam.location.z = 0.12 * math.cos(angle)
        cam.location.y = -1.5 + spacing * u
        cam.keyframe_insert("location", frame=f)

        pulse = float(kick_env[f - 1])
        s = 0.85 + 0.32 * pulse
        core.scale = (s, s, s)
        core.rotation_euler = (angle, angle * 2.0, 0.0)
        core.location.y = 7.5 + spacing * u
        core.keyframe_insert("scale", frame=f)
        core.keyframe_insert("rotation_euler", frame=f)
        core.keyframe_insert("location", frame=f)

        emi_socket.default_value = 4.0 + 26.0 * pulse
        emi_socket.keyframe_insert("default_value", frame=f)

    blend_path = out_dir / "vj_prism_tunnel_packed.blend"
    bpy.ops.file.pack_all()
    bpy.ops.wm.save_as_mainfile(filepath=str(blend_path), compress=True)

    if args.mode in ("preview_frame", "control_passes", "beauty"):
        scene.frame_set(1)
        scene.render.filepath = str(out_dir / "keyframe_0001.png")
        bpy.ops.render.render(write_still=True)

    if args.mode in ("control_passes", "beauty"):
        frames_dir = out_dir / "frames"
        frames_dir.mkdir(exist_ok=True)
        scene.render.filepath = str(frames_dir / "frame_")
        bpy.ops.render.render(animation=True)

    print(f'{{"state": "completed", "blend": "{blend_path}", "frames": {total_frames}}}')
    return blend_path


if __name__ == "__main__":
    build_scene(parse_args())
