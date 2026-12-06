"""ComfyUI custom node adapter for mmh3's local Apple Metal audio-video pipeline."""

from __future__ import annotations

import io
import os
import subprocess
import tempfile
import wave
from pathlib import Path

import folder_paths
import numpy as np
import torch
from comfy import model_management
from comfy_api.latest import InputImpl, Types
from PIL import Image

FAST_PATCH = "minimax_h3_fasth3_vsa_datafree_patch_rank64.safetensors"
DMAD = "minimax_h3_dmad_4step_full_critic_rank128_bf16.safetensors"
TURBO = "minimax_h3_fl2v_turbo_4step_v1.2_768p_comfyui_bf16.safetensors"
REF_TURBO = "minimax_h3_ref2v_turbo_8step_v1.0_768p_comfyui_bf16.safetensors"
LMS_UPSCALER = "h3_upscaler_lms_v0.1_fp32.safetensors"

PRESETS = {
    "FastH3 4-Step": ["--steps", "4", "--patch", FAST_PATCH],
    "DMAD Full Critic 4-Step": ["--steps", "4", "--shift-video", "12", "--shift-audio", "2", "--sampler", "renoise", "--attention", "sol", "--sparse-start", "0", "--lora", DMAD],
    "LightX2V FL2VA 4-Step": ["--steps", "4", "--shift-video", "6", "--shift-audio", "3", "--attention", "sol", "--sparse-start", "0", "--lora", TURBO],
    "LightX2V Ref2VA 8-Step": ["--steps", "8", "--shift-video", "6", "--shift-audio", "3", "--attention", "sol", "--sparse-start", "0", "--lora", REF_TURBO],
    "Pika Flex HD FL2VA 8-Step": ["--steps", "8", "--shift-video", "6", "--shift-audio", "3", "--lora", "pika_h3_flex_turbo_8step_hd_fl2va.safetensors"],
    "Pika Flex HD Ref2VA 8-Step": ["--steps", "8", "--shift-video", "12", "--shift-audio", "3", "--lora", "pika_h3_flex_turbo_8step_hd_ref2va.safetensors"],
    "LightX2V FL2VA 8-Step": ["--steps", "8", "--shift-video", "6", "--shift-audio", "3", "--attention", "sol", "--sparse-start", "0", "--lora", "minimax_h3_fl2v_turbo_8step_v1.0_768p_comfyui_bf16.safetensors"],
    "DMAD Full Critic 8-Step": ["--steps", "8", "--shift-video", "12", "--shift-audio", "2", "--sampler", "renoise", "--attention", "sol", "--sparse-start", "0", "--lora", "dmad_minimax_h3_8step_full_critic_comfyui.safetensors"],
    "Pika Flex HD FL2VA 8-Step Renoise": ["--steps", "8", "--shift-video", "12", "--shift-audio", "3", "--sampler", "renoise", "--lora", "pika_h3_flex_turbo_8step_hd_fl2va.safetensors"],
    "H3 Base 20-Step": ["--steps", "20"],
}


def resolve_runtime() -> Path:
    env_bin = os.environ.get("MM_H3_RUNTIME")
    if env_bin:
        return Path(env_bin).expanduser()
    return Path(folder_paths.base_path).parent / "runtime" / "mmh3" / "mmh3"


def write_image(path: Path, frame: torch.Tensor) -> str:
    pixels = frame.detach().cpu().clamp(0, 1).mul(255).round().to(dtype=torch.uint8).numpy()
    Image.fromarray(pixels).convert("RGB").save(path)
    return str(path)


def write_audio(path: Path, audio: dict) -> str:
    signal = audio["waveform"][0].detach().float().cpu().numpy().T
    samples = np.rint(np.clip(signal, -1, 1) * 32767).astype("<i2")
    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(samples.shape[1])
        wav.setsampwidth(2)
        wav.setframerate(int(audio["sample_rate"]))
        wav.writeframes(samples.tobytes())
    return str(path)


def sampling_arguments(preset: str, sampling: dict | None, width: int, height: int, uses_media: bool) -> list[str]:
    baseline = PRESETS[preset]
    options = dict(zip(baseline[::2], baseline[1::2]))
    if sampling:
        for field, option in [("video_shift", "--shift-video"), ("audio_shift", "--shift-audio")]:
            if field in sampling:
                options[option] = str(sampling[field])
        if "draft_steps" in sampling:
            steps = sampling["draft_steps"]
            if uses_media:
                raise ValueError("Half-resolution draft steps only support text-to-video (disconnect frame/ref inputs).")
            if width % 64 or height % 64:
                raise ValueError("Width and height must be multiples of 64 when draft_steps is enabled.")
            if not 0 < steps < int(options["--steps"]):
                raise ValueError("draft_steps must be strictly less than total preset steps.")
            options["--draft-steps"] = str(steps)
            if sampling["upscale"] == "LMS 2x":
                options["--latent-upscaler"] = LMS_UPSCALER
    return [part for pair in options.items() for part in pair]


class LocalH3AVShifts:
    CATEGORY = "Video/MiniMax H3"
    RETURN_TYPES = ("H3_METAL_SAMPLING",)
    RETURN_NAMES = ("sampling",)
    FUNCTION = "configure"

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "video_shift": ("FLOAT", {"default": 6.0, "min": 0.1, "max": 100.0, "step": 0.1}),
                "audio_shift": ("FLOAT", {"default": 3.0, "min": 0.1, "max": 100.0, "step": 0.1}),
            }
        }

    def configure(self, video_shift, audio_shift):
        return ({"video_shift": video_shift, "audio_shift": audio_shift},)


class LocalH3DraftSteps:
    CATEGORY = "Video/MiniMax H3"
    RETURN_TYPES = ("H3_METAL_SAMPLING",)
    RETURN_NAMES = ("sampling",)
    FUNCTION = "configure"

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "draft_steps": ("INT", {"default": 2, "min": 1, "max": 19}),
                "upscale": (["LMS 2x", "Bilinear 2x"],),
            },
            "optional": {"sampling": ("H3_METAL_SAMPLING",)},
        }

    def configure(self, draft_steps, upscale, sampling=None):
        return ({**(sampling or {}), "draft_steps": draft_steps, "upscale": upscale},)


class LocalH3MetalVideo:
    CATEGORY = "Video/MiniMax H3"
    RETURN_TYPES = ("VIDEO",)
    FUNCTION = "generate"

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "prompt": ("STRING", {"multiline": True, "default": "A brushed brass pendulum swings gently in warm studio sunlight. A crisp metallic tick echoes softly."}),
                "preset": (list(PRESETS),),
                "width": ("INT", {"default": 512, "min": 128, "max": 1344, "step": 32}),
                "height": ("INT", {"default": 288, "min": 128, "max": 1344, "step": 32}),
                "frames": ("INT", {"default": 39, "min": 5, "max": 362, "step": 17, "tooltip": "24 fps; valid golden frame counts follow 17n+5 (5, 22, 39, 56, 73, 90, 107, 124, 141...)"}),
                "seed": ("INT", {"default": 42, "min": 0, "max": (1 << 53) - 1, "control_after_generate": True}),
            },
            "optional": {
                "first_frame": ("IMAGE",),
                "last_frame": ("IMAGE",),
                "reference_image": ("IMAGE",),
                "reference_video": ("VIDEO",),
                "reference_audio": ("AUDIO",),
                "sampling": ("H3_METAL_SAMPLING",),
            },
        }

    def generate(
        self, prompt, preset, width, height, frames, seed,
        first_frame=None, last_frame=None, reference_image=None,
        reference_video=None, reference_audio=None, sampling=None,
    ):
        runtime = resolve_runtime()
        if not runtime.is_file():
            raise RuntimeError(f"mmh3 Metal binary not found at {runtime} (set MM_H3_RUNTIME)")
        has_ref = any(v is not None for v in (reference_image, reference_video, reference_audio))
        if has_ref and preset not in ("LightX2V Ref2VA 8-Step", "Pika Flex HD Ref2VA 8-Step", "H3 Base 20-Step"):
            raise ValueError("Reference inputs require a Ref2VA preset or H3 Base 20-Step.")
        if "Ref2VA" in preset and not has_ref:
            raise ValueError("Connect at least one reference image, video, or audio input.")
        if has_ref and (first_frame is not None or last_frame is not None):
            raise ValueError("First/last frame conditioning and multi-reference use distinct diffusion backbones; pick one.")
        if reference_image is not None and len(reference_image) > 9:
            raise ValueError("At most 9 reference images are supported per call.")
        if width % 32 or height % 32:
            raise ValueError("Width and height must be multiples of 32.")
        if not prompt.strip():
            raise ValueError("Prompt must not be empty.")

        vram_budget = os.environ.get("MM_H3_VRAM_BUDGET", "14")
        options = sampling_arguments(preset, sampling, width, height, has_ref or first_frame is not None or last_frame is not None)
        with tempfile.TemporaryDirectory(prefix="h3-metal-", dir=folder_paths.get_temp_directory()) as tmp:
            staging = Path(tmp)
            output = staging / "take.mp4"
            command = [
                str(runtime), "generate", "--models", folder_paths.models_dir, "--out", str(output),
                "--prompt", prompt, "--width", str(width), "--height", str(height),
                "--frames", str(frames), "--seed", str(seed), "--vram-budget", str(vram_budget), *options,
            ]
            for role, value in [("first-frame", first_frame), ("last-frame", last_frame)]:
                if value is not None:
                    command.extend([f"--{role}", write_image(staging / f"{role}.png", value[0])])
            if reference_image is not None:
                for i, frame in enumerate(reference_image):
                    command.extend(["--reference", write_image(staging / f"reference-{i}.png", frame)])
            if reference_video is not None:
                src = staging / "reference.mp4"
                reference_video.save_to(str(src), format=Types.VideoContainer("mp4"), codec=Types.VideoCodec("h264"))
                command.extend(["--reference-video", str(src)])
            if reference_audio is not None:
                command.extend(["--reference-audio", write_audio(staging / "reference.wav", reference_audio)])

            model_management.unload_all_models()
            model_management.soft_empty_cache()
            logpath = staging / "render.log"
            with logpath.open("w", encoding="utf-8") as log:
                process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT)
                try:
                    while process.poll() is None:
                        model_management.throw_exception_if_processing_interrupted()
                        try:
                            process.wait(timeout=0.5)
                        except subprocess.TimeoutExpired:
                            continue
                finally:
                    if process.poll() is None:
                        process.terminate()
                        try:
                            process.wait(timeout=3)
                        except subprocess.TimeoutExpired:
                            process.kill()
                            process.wait()
            if process.returncode != 0 or not output.exists():
                raise RuntimeError(logpath.read_text(errors="replace")[-4500:] or f"mmh3 exited {process.returncode}")
            return (InputImpl.VideoFromFile(io.BytesIO(output.read_bytes())),)


NODE_CLASS_MAPPINGS = {
    "LocalH3MetalVideo": LocalH3MetalVideo,
    "LocalH3AVShifts": LocalH3AVShifts,
    "LocalH3DraftSteps": LocalH3DraftSteps,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "LocalH3MetalVideo": "MiniMax H3 · Local Metal A/V Video",
    "LocalH3AVShifts": "MiniMax H3 · Separate A/V Shifts",
    "LocalH3DraftSteps": "MiniMax H3 · Half-Res Draft & 2x Refine",
}
