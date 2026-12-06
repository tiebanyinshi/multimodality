#!/usr/bin/env python3
"""Streaming 4K 10-bit seamless loop mastering CLI.

Implements:
1. A->B + B->A duplicate boundary frame removal and symmetric cosine micro-feathering
2. Cyclic boundary padding ([tail] + body + [head]) before motion-compensated frame interpolation
3. Equal-power wrap-around audio crossfade (or external DJ track / mute)
4. Zero-OOM frame-by-frame Real-ESRGAN (Apple MPS / CUDA via spandrel) or Lanczos + deband
5. Simultaneous H.264 High (8-bit) and H.265 Main10 (`yuv420p10le`, `hvc1`) master encoding + seam RMSE QA
"""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import tempfile
import wave
from fractions import Fraction
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]


def load_dotenv() -> None:
    env_path = ROOT / ".env"
    if not env_path.is_file():
        return
    for raw in env_path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip().strip("'\""))


def ffmpeg_bin() -> str:
    return os.environ.get("MM_FFMPEG_BIN", "ffmpeg")


def ffprobe_bin() -> str:
    return os.environ.get("MM_FFPROBE_BIN", "ffprobe")


def probe_video_geometry(path: Path) -> tuple[int, int, float, bool]:
    cmd = [
        ffprobe_bin(), "-v", "error", "-show_entries",
        "stream=codec_type,width,height,r_frame_rate", "-of", "json", str(path),
    ]
    info = json.loads(subprocess.run(cmd, capture_output=True, text=True, check=True).stdout)
    streams = info.get("streams", [])
    v = next(s for s in streams if s["codec_type"] == "video")
    num, den = (v["r_frame_rate"].split("/") + ["1"])[:2]
    fps = float(num) / float(den) if float(den) else 24.0
    has_audio = any(s["codec_type"] == "audio" for s in streams)
    return int(v["width"]), int(v["height"]), fps, has_audio


def decode_rgb_frames(path: Path, width: int, height: int) -> list[np.ndarray]:
    raw = subprocess.run(
        [ffmpeg_bin(), "-v", "error", "-i", str(path), "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
        capture_output=True, check=True,
    ).stdout
    frame_bytes = width * height * 3
    count = len(raw) // frame_bytes
    if count < 4:
        raise ValueError(f"Clip {path} has too few frames ({count})")
    return [np.frombuffer(raw[i * frame_bytes : (i + 1) * frame_bytes], dtype=np.uint8).reshape(height, width, 3).copy() for i in range(count)]


def cosine_blend(a: np.ndarray, b: np.ndarray, alpha: float) -> np.ndarray:
    w = 0.5 - 0.5 * math.cos(math.pi * alpha)
    mixed = a.astype(np.float32) * (1.0 - w) + b.astype(np.float32) * w
    return np.clip(np.rint(mixed), 0, 255).astype(np.uint8)


def assemble_ab_ba(s1: list[np.ndarray], s2: list[np.ndarray], blend_frames: int = 3) -> list[np.ndarray]:
    if s1[0].shape != s2[0].shape:
        raise ValueError(f"Shot dimensions mismatch: {s1[0].shape} vs {s2[0].shape}")
    part1 = [f.copy() for f in s1]
    part2 = [f.copy() for f in s2[1:-1]]  # Drop duplicate B (s2[0]) and duplicate A (s2[-1])
    k = max(0, min(blend_frames, len(part1) // 4, len(part2) // 4))
    for i in range(k):
        alpha = (i + 1) / (k + 1)
        part1[len(part1) - k + i] = cosine_blend(part1[len(part1) - k + i], s2[i], alpha * 0.5)
        part2[len(part2) - k + i] = cosine_blend(part2[len(part2) - k + i], s1[0], (alpha**1.6) * 0.35)
    return part1 + part2


def cyclic_resample(frames: list[np.ndarray], target_fps: int, target_frames: int, interp: str, work_dir: Path) -> Path:
    h, w, _ = frames[0].shape
    m = len(frames)
    pad = min(8, m // 3)
    padded = frames[-pad:] + frames + frames[:pad]
    r_in = Fraction(m * target_fps, target_frames).limit_denominator(100000)
    start_out = int(round(pad * target_frames / m))
    padded_mkv = work_dir / "padded.mkv"
    interp_mkv = work_dir / "interp.mkv"

    proc = subprocess.Popen(
        [
            ffmpeg_bin(), "-nostdin", "-y", "-v", "error",
            "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}",
            "-r", f"{r_in.numerator}/{r_in.denominator}", "-i", "pipe:0",
            "-c:v", "ffv1", "-level", "3", "-pix_fmt", "rgb24", str(padded_mkv),
        ],
        stdin=subprocess.PIPE,
    )
    assert proc.stdin is not None
    for f in padded:
        proc.stdin.write(f.tobytes())
    proc.stdin.close()
    if proc.wait() != 0:
        raise RuntimeError("Failed writing cyclic buffer video")

    fps_flt = (
        f"minterpolate=fps={target_fps}:mi_mode=mci:mc_mode=aobmc:me_mode=bidir:vsbmc=1:scd=none"
        if interp == "mci"
        else f"fps={target_fps}"
    )
    vf = f"{fps_flt},trim=start_frame={start_out}:end_frame={start_out + target_frames},setpts=N/({target_fps}*TB)"
    subprocess.run(
        [
            ffmpeg_bin(), "-nostdin", "-y", "-v", "error", "-i", str(padded_mkv),
            "-vf", vf, "-frames:v", str(target_frames), "-r", str(target_fps),
            "-c:v", "ffv1", "-level", "3", "-pix_fmt", "rgb24", str(interp_mkv),
        ],
        check=True,
    )
    padded_mkv.unlink(missing_ok=True)
    return interp_mkv


def build_wrap_audio(sources: list[Path], custom_audio: Path | None, mute: bool, duration: float, crossfade: float, work_dir: Path) -> Path | None:
    if mute:
        return None
    sr = 48000
    target_n = int(round(duration * sr))
    xf_n = min(int(round(crossfade * sr)), target_n // 8)
    desired_n = target_n + xf_n
    raw_pcm = work_dir / "audio.f32"

    if custom_audio:
        subprocess.run([ffmpeg_bin(), "-nostdin", "-y", "-v", "error", "-i", str(custom_audio), "-ar", str(sr), "-ac", "2", "-f", "f32le", str(raw_pcm)], check=True)
    else:
        valid = [p for p in sources if probe_video_geometry(p)[3]]
        if not valid:
            return None
        concat_file = work_dir / "concat.txt"
        concat_file.write_text("".join(f"file '{p.resolve()}'\n" for p in valid), encoding="utf-8")
        subprocess.run([ffmpeg_bin(), "-nostdin", "-y", "-v", "error", "-f", "concat", "-safe", "0", "-i", str(concat_file), "-vn", "-ar", str(sr), "-ac", "2", "-f", "f32le", str(raw_pcm)], check=True)

    pcm = np.frombuffer(raw_pcm.read_bytes(), dtype=np.float32).reshape(-1, 2).copy()
    if len(pcm) == 0:
        return None
    if len(pcm) < desired_n:
        pcm = np.concatenate([pcm, np.zeros((desired_n - len(pcm), 2), dtype=np.float32)], axis=0)
    else:
        pcm = pcm[:desired_n]

    loop_pcm = pcm[:target_n].copy()
    if xf_n > 0:
        tail = pcm[target_n : target_n + xf_n]
        t = np.linspace(0.0, 0.5 * math.pi, xf_n, dtype=np.float32)[:, None]
        loop_pcm[:xf_n] = loop_pcm[:xf_n] * np.sin(t) + tail * np.cos(t)

    peak = float(np.max(np.abs(loop_pcm)))
    if peak > 0.944:
        loop_pcm *= 0.944 / peak

    out_wav = work_dir / "master_audio.wav"
    pcm16 = np.rint(np.clip(loop_pcm, -1.0, 1.0) * 32767.0).astype("<i2")
    with wave.open(str(out_wav), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm16.tobytes())
    return out_wav


def encode_dual_masters(
    interp_video: Path, audio_wav: Path | None, out_h264: Path, out_h265: Path,
    target_w: int, target_h: int, fps: int, upscale_mode: str, esrgan_model: Path | None,
) -> None:
    fit = f"scale={target_w}:{target_h}:flags=lanczos:force_original_aspect_ratio=increase,crop={target_w}:{target_h},setsar=1"
    post = f"{fit},deband=1thr=0.018:2thr=0.018:3thr=0.018:blur=1"
    if upscale_mode == "lanczos":
        post += ",unsharp=5:5:0.55:3:3:0.25"

    def build_ffmpeg_cmd(src_args: list[str]) -> list[str]:
        cmd = [ffmpeg_bin(), "-nostdin", "-y", "-v", "error", *src_args]
        if audio_wav:
            cmd.extend(["-i", str(audio_wav)])
        cmd.extend(["-filter_complex", f"[0:v]{post},split=2[v0][v1]"])
        audio_map = ["-map", "1:a:0", "-c:a", "aac", "-b:a", "320k", "-ar", "48000", "-shortest"] if audio_wav else ["-an"]
        cmd.extend([
            "-map", "[v0]", *audio_map,
            "-c:v", "libx264", "-preset", "medium", "-profile:v", "high", "-crf", "16",
            "-g", str(fps), "-sc_threshold", "0", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(out_h264),
            "-map", "[v1]", *audio_map,
            "-c:v", "libx265", "-preset", "medium", "-profile:v", "main10", "-tag:v", "hvc1", "-crf", "18",
            "-x265-params", f"keyint={fps}:min-keyint={fps}:scenecut=0:log-level=error",
            "-pix_fmt", "yuv420p10le", "-movflags", "+faststart", str(out_h265),
        ])
        return cmd

    if upscale_mode == "lanczos":
        subprocess.run(build_ffmpeg_cmd(["-i", str(interp_video)]), check=True)
        return

    import spandrel
    import torch

    if not esrgan_model or not esrgan_model.is_file():
        raise FileNotFoundError(f"Real-ESRGAN weight not found: {esrgan_model}")
    device = torch.device("mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu"))
    model = spandrel.ModelLoader(device=device).load_from_file(str(esrgan_model)).eval()
    src_w, src_h, _, _ = probe_video_geometry(interp_video)
    scale = int(getattr(model, "scale", 4))
    enc = subprocess.Popen(
        build_ffmpeg_cmd(["-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{src_w * scale}x{src_h * scale}", "-r", str(fps), "-i", "pipe:0"]),
        stdin=subprocess.PIPE,
    )
    assert enc.stdin is not None
    for frame in decode_rgb_frames(interp_video, src_w, src_h):
        with torch.no_grad():
            inp = torch.from_numpy(frame).permute(2, 0, 1).float().div(255.0).unsqueeze(0).to(device)
            sr_frame = model(inp).squeeze(0).clamp(0, 1).mul(255.0).round().byte().permute(1, 2, 0).cpu().numpy()
        enc.stdin.write(sr_frame.tobytes())
    enc.stdin.close()
    if enc.wait() != 0:
        raise RuntimeError("Streaming Real-ESRGAN FFmpeg encode failed")


def run_self_test() -> int:
    with tempfile.TemporaryDirectory(prefix="mm-master-selftest-") as tmp:
        wdir = Path(tmp)
        s1, s2 = wdir / "s1.mp4", wdir / "s2.mp4"
        for out in (s1, s2):
            subprocess.run([
                ffmpeg_bin(), "-y", "-v", "error",
                "-f", "lavfi", "-i", "color=c=0x101828:s=160x90:r=24:d=0.5",
                "-f", "lavfi", "-i", "sine=frequency=220:sample_rate=48000:duration=0.5",
                "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", str(out),
            ], check=True)
        w, h, _, _ = probe_video_geometry(s1)
        merged = assemble_ab_ba(decode_rgb_frames(s1, w, h), decode_rgb_frames(s2, w, h))
        interp = cyclic_resample(merged, 24, 24, "fps", wdir)
        wav = build_wrap_audio([s1, s2], None, False, 1.0, 0.1, wdir)
        h264, h265 = wdir / "master_h264.mp4", wdir / "master_h265_10bit.mp4"
        encode_dual_masters(interp, wav, h264, h265, 320, 180, 24, "lanczos", None)
        assert h264.is_file() and h265.is_file()
        print(json.dumps({"self_test": "passed", "h264_bytes": h264.stat().st_size, "h265_bytes": h265.stat().st_size}))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shot1", type=Path, help="Clip 1 (A->B or full raw loop)")
    parser.add_argument("--shot2", type=Path, help="Optional Clip 2 (B->A)")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "output" / "master_loop")
    parser.add_argument("--width", type=int, default=3840)
    parser.add_argument("--height", type=int, default=2160)
    parser.add_argument("--duration", type=float, default=10.0)
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--interp", choices=("mci", "fps"), default="mci")
    parser.add_argument("--upscale", choices=("realesrgan", "lanczos"), default="lanczos")
    parser.add_argument("--esrgan-weight", type=Path, help="Path to Real-ESRGAN .pth file")
    parser.add_argument("--audio", type=Path, help="Optional external WAV/MP3 audio bed")
    parser.add_argument("--mute", action="store_true")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    load_dotenv()

    if args.self_test:
        return run_self_test()
    if not args.shot1 or not args.shot1.is_file():
        parser.error("Provide --shot1 or --self-test")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    w, h, _, _ = probe_video_geometry(args.shot1)
    f1 = decode_rgb_frames(args.shot1, w, h)
    frames = assemble_ab_ba(f1, decode_rgb_frames(args.shot2, w, h)) if args.shot2 else f1
    target_frames = int(round(args.duration * args.fps))

    with tempfile.TemporaryDirectory(prefix="mm-master-", dir=args.out_dir) as tmp:
        wdir = Path(tmp)
        interp = cyclic_resample(frames, args.fps, target_frames, args.interp, wdir)
        sources = [args.shot1] + ([args.shot2] if args.shot2 else [])
        wav = build_wrap_audio(sources, args.audio, args.mute, args.duration, 0.25, wdir)
        out_h264 = args.out_dir / "master_4k_h264.mp4"
        out_h265 = args.out_dir / "master_4k_h265_10bit.mp4"
        weight = args.esrgan_weight
        if args.upscale == "realesrgan" and weight is None and os.environ.get("MM_COMFY_ROOT"):
            weight = Path(os.environ["MM_COMFY_ROOT"]) / "models/upscale_models/realesr-general-x4v3.pth"
        encode_dual_masters(interp, wav, out_h264, out_h265, args.width, args.height, args.fps, args.upscale, weight)

    seam_rmse = float(np.sqrt(np.mean((frames[0].astype(np.float32) - frames[-1].astype(np.float32)) ** 2)))
    report = {
        "state": "completed",
        "h264_master": str(out_h264),
        "h265_10bit_master": str(out_h265),
        "target_frames": target_frames,
        "pre_upscale_seam_rmse": round(seam_rmse, 3),
    }
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
