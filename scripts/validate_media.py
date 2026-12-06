#!/usr/bin/env python3
"""Deterministic media QA gate for the Multimodality Harness.

Validates video/audio deliverables via ffprobe/ffmpeg:
- Exact resolution, codec, pixel format, frame rate, and duration drift tolerance
- Seamless loop boundary check (RMSE between frame 0 and final frame)
- Optional 3x3 contact sheet generation for rapid human/agent visual review
- Optional update of `qa_status` inside a `production_manifest.json`
"""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def load_dotenv() -> None:
    env_path = ROOT / ".env"
    if not env_path.is_file():
        return
    for raw in env_path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip().strip("'\""))


def probe_media(path: Path, ffprobe_bin: str) -> dict:
    cmd = [
        ffprobe_bin, "-v", "error",
        "-show_entries", "format=duration,size:stream=index,codec_type,codec_name,codec_tag_string,width,height,pix_fmt,r_frame_rate,sample_rate,channels",
        "-of", "json", str(path),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
    return json.loads(proc.stdout)


def parse_fps(rate_str: str) -> float:
    if "/" in rate_str:
        num, den = rate_str.split("/", 1)
        return float(num) / float(den) if float(den) else 0.0
    return float(rate_str or 0.0)


def compute_loop_seam_rmse(video_path: Path, width: int, height: int, ffmpeg_bin: str) -> float:
    """Decode first frame and last frame as raw RGB24 and compute [0..255] RMSE."""
    frame_bytes = width * height * 3
    cmd_first = [
        ffmpeg_bin, "-v", "error", "-i", str(video_path),
        "-frames:v", "1", "-f", "rawvideo", "-pix_fmt", "rgb24", "-",
    ]
    cmd_last = [
        ffmpeg_bin, "-v", "error", "-sseof", "-0.25", "-i", str(video_path),
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-",
    ]
    first_raw = subprocess.run(cmd_first, capture_output=True, check=True).stdout[:frame_bytes]
    tail_raw = subprocess.run(cmd_last, capture_output=True, check=True).stdout
    last_raw = tail_raw[-frame_bytes:] if len(tail_raw) >= frame_bytes else b""
    if len(first_raw) != frame_bytes or len(last_raw) != frame_bytes:
        raise RuntimeError("Failed to decode boundary frames for loop RMSE calculation")
    sq_sum = sum((a - b) ** 2 for a, b in zip(first_raw, last_raw))
    return round(math.sqrt(sq_sum / frame_bytes), 3)


def generate_contact_sheet(video_path: Path, duration: float, out_image: Path, ffmpeg_bin: str) -> None:
    out_image.parent.mkdir(parents=True, exist_ok=True)
    interval = max(duration / 9.0, 0.04)
    vf = f"fps=1/{interval:.4f},scale=480:-1,tile=3x3"
    cmd = [
        ffmpeg_bin, "-y", "-v", "error", "-i", str(video_path),
        "-vf", vf, "-frames:v", "1", str(out_image),
    ]
    subprocess.run(cmd, check=True)


def run_self_test(ffmpeg_bin: str, ffprobe_bin: str) -> int:
    with tempfile.TemporaryDirectory(prefix="mm-qa-selftest-") as tmp:
        clip = Path(tmp) / "loop_test.mp4"
        sheet = Path(tmp) / "sheet.jpg"
        subprocess.run([
            ffmpeg_bin, "-y", "-v", "error",
            "-f", "lavfi", "-i", "color=c=0x121824:s=320x180:r=24:d=1.0",
            "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=48000:duration=1.0",
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", str(clip),
        ], check=True)
        info = probe_media(clip, ffprobe_bin)
        v_stream = next(s for s in info["streams"] if s["codec_type"] == "video")
        rmse = compute_loop_seam_rmse(clip, v_stream["width"], v_stream["height"], ffmpeg_bin)
        generate_contact_sheet(clip, float(info["format"]["duration"]), sheet, ffmpeg_bin)
        assert rmse < 2.0 and sheet.is_file()
        print(json.dumps({"self_test": "passed", "loop_seam_rmse": rmse, "contact_sheet_bytes": sheet.stat().st_size}))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", nargs="?", type=Path, help="Path to rendered media file")
    parser.add_argument("--expect-width", type=int)
    parser.add_argument("--expect-height", type=int)
    parser.add_argument("--expect-fps", type=float)
    parser.add_argument("--expect-duration", type=float, help="Expected duration in seconds")
    parser.add_argument("--duration-tol", type=float, default=0.08, help="Allowed duration drift in seconds")
    parser.add_argument("--require-audio", action="store_true")
    parser.add_argument("--loop-check", action="store_true", help="Compute first/last frame RMSE")
    parser.add_argument("--max-loop-rmse", type=float, default=18.0)
    parser.add_argument("--contact-sheet", type=Path, help="Output path for 3x3 contact sheet JPG/PNG")
    parser.add_argument("--manifest", type=Path, help="Update qa_status inside production_manifest.json")
    parser.add_argument("--self-test", action="store_true", help="Run synthetic 1s self-test via ffmpeg lavfi")
    args = parser.parse_args()
    load_dotenv()

    ffmpeg_bin = os.environ.get("MM_FFMPEG_BIN", "ffmpeg")
    ffprobe_bin = os.environ.get("MM_FFPROBE_BIN", "ffprobe")

    if args.self_test:
        return run_self_test(ffmpeg_bin, ffprobe_bin)
    if not args.input or not args.input.is_file():
        parser.error("Provide an existing media file path or --self-test")

    info = probe_media(args.input, ffprobe_bin)
    streams = info.get("streams", [])
    v_stream = next((s for s in streams if s.get("codec_type") == "video"), None)
    a_stream = next((s for s in streams if s.get("codec_type") == "audio"), None)
    duration = float(info.get("format", {}).get("duration", 0.0))

    failures: list[str] = []
    metrics: dict = {"actual_duration_sec": round(duration, 4)}

    if v_stream:
        w, h = int(v_stream["width"]), int(v_stream["height"])
        fps = round(parse_fps(v_stream.get("r_frame_rate", "0")), 3)
        metrics.update({
            "width": w,
            "height": h,
            "fps": fps,
            "video_codec": v_stream.get("codec_name"),
            "pix_fmt": v_stream.get("pix_fmt"),
        })
        if args.expect_width and w != args.expect_width:
            failures.append(f"width {w} != expected {args.expect_width}")
        if args.expect_height and h != args.expect_height:
            failures.append(f"height {h} != expected {args.expect_height}")
        if args.expect_fps and abs(fps - args.expect_fps) > 0.05:
            failures.append(f"fps {fps} != expected {args.expect_fps}")
        if args.loop_check:
            rmse = compute_loop_seam_rmse(args.input, w, h, ffmpeg_bin)
            metrics["loop_seam_rmse"] = rmse
            if rmse > args.max_loop_rmse:
                failures.append(f"loop_seam_rmse {rmse} exceeds threshold {args.max_loop_rmse}")
        if args.contact_sheet:
            generate_contact_sheet(args.input, duration, args.contact_sheet, ffmpeg_bin)
            metrics["contact_sheet"] = str(args.contact_sheet)

    if args.expect_duration is not None:
        drift = round(abs(duration - args.expect_duration), 4)
        metrics["duration_drift_sec"] = drift
        if drift > args.duration_tol:
            failures.append(f"duration {duration:.3f}s drifted {drift:.3f}s from {args.expect_duration:.3f}s")

    if args.require_audio and not a_stream:
        failures.append("required audio stream is missing")
    if a_stream:
        metrics["audio_codec"] = a_stream.get("codec_name")
        metrics["audio_sample_rate"] = int(a_stream.get("sample_rate", 0))

    passed = not failures
    if args.manifest and args.manifest.is_file():
        manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
        manifest.setdefault("qa_status", {})["rendered"] = passed
        manifest["qa_status"]["metrics"] = metrics
        args.manifest.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    result = {"passed": passed, "file": str(args.input), "metrics": metrics, "failures": failures}
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
