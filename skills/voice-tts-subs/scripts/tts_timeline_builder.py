#!/usr/bin/env python3
"""Sample-accurate TTS timeline, warm voice mastering, and SRT/ASS subtitle builder.

Uses Apple Silicon `mlx-audio` (`Qwen3-TTS`) when installed, while keeping HF cache
isolated via `MM_HF_CACHE`. Supports `--self-test` offline verification.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import wave
from dataclasses import dataclass
from math import gcd
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]


def configure_hf_cache() -> None:
    cache_dir = os.environ.get("MM_HF_CACHE")
    if cache_dir:
        Path(cache_dir).expanduser().mkdir(parents=True, exist_ok=True)
        os.environ.setdefault("HF_HOME", str(Path(cache_dir).expanduser()))
    os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")


configure_hf_cache()

import numpy as np
from scipy.signal import butter, resample_poly, sosfiltfilt

TARGET_SR = 48000
DEFAULT_MODEL = os.environ.get("QWEN3_TTS_MODEL", "mlx-community/Qwen3-TTS-12Hz-1.7B-CustomVoice-8bit")
DEFAULT_INSTRUCT = (
    "自然真诚的成年中国女性声音，温柔清澈、平静舒缓、毫无刻意表演感。"
    "用缓慢、舒服、像日常轻声陪伴一样的语气讲述，声音松软平稳，不要播音腔。"
)


@dataclass(frozen=True)
class Cue:
    idx: int
    subtitle: str
    text: str
    gap_weight: float = 1.0
    min_gap_s: float = 1.5
    rest_subtitle: str | None = None
    seed: int = 42


def write_wav_pcm16(path: Path, wav: np.ndarray, sr: int) -> None:
    arr = np.clip(wav, -1.0, 1.0)
    if arr.ndim == 1:
        arr = arr[:, None]
    pcm16 = np.rint(arr * 32767.0).astype("<i2")
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(arr.shape[1])
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm16.tobytes())


def read_wav_mono_f32(path: Path) -> tuple[np.ndarray, int]:
    with wave.open(str(path), "rb") as wf:
        sr = wf.getframerate()
        ch = wf.getnchannels()
        raw = np.frombuffer(wf.readframes(wf.getnframes()), dtype="<i2").astype(np.float32) / 32768.0
    if ch > 1:
        raw = raw.reshape(-1, ch).mean(axis=1)
    return raw, sr


def trim_edges(wav: np.ndarray, sr: int, thresh_db: float = -46.0, pad_s: float = 0.14) -> np.ndarray:
    peak = float(np.max(np.abs(wav))) if wav.size else 0.0
    if peak < 1e-6:
        return wav
    thresh = peak * (10.0 ** (thresh_db / 20.0))
    win = max(1, int(sr * 0.02))
    env = np.convolve(np.abs(wav), np.ones(win) / win, mode="same")
    active = np.flatnonzero(env > thresh)
    if active.size == 0:
        return wav
    pad = int(sr * pad_s)
    out = wav[max(0, int(active[0]) - pad) : min(len(wav), int(active[-1]) + pad)].copy()
    fade = min(int(sr * 0.03), len(out) // 4)
    if fade > 1:
        out[:fade] *= np.linspace(0.0, 1.0, fade, dtype=np.float32)
        out[-fade:] *= np.linspace(1.0, 0.0, fade, dtype=np.float32)
    return out


def warm_voice_master(wav: np.ndarray, sr: int, target_rms_db: float = -21.0) -> np.ndarray:
    rms = float(np.sqrt(np.mean(wav.astype(np.float64) ** 2)))
    if rms > 1e-7:
        gain = min((10.0 ** (target_rms_db / 20.0)) / rms, (10.0 ** (-2.0 / 20.0)) / max(float(np.max(np.abs(wav))), 1e-6))
        wav = (wav * gain).astype(np.float32)
    x = wav.astype(np.float64)
    x = sosfiltfilt(butter(2, 75.0 / (sr * 0.5), btype="highpass", output="sos"), x)
    lp = sosfiltfilt(butter(2, min(6800.0, sr * 0.45) / (sr * 0.5), btype="lowpass", output="sos"), x)
    x = 0.55 * lp + 0.45 * x
    ir = np.zeros(int(sr * 0.14), dtype=np.float64)
    ir[0] = 1.0
    for ms, g in [(19, 0.048), (37, 0.030), (61, 0.018)]:
        idx = int(sr * ms / 1000.0)
        if idx < len(ir):
            ir[idx] += g
    wet = np.convolve(x, ir, mode="full")[: len(x)]
    lim = 10.0 ** (-2.0 / 20.0)
    if np.max(np.abs(wet)) > lim * 0.85:
        wet = lim * np.tanh(wet / lim)
    return wet.astype(np.float32)


def resample_mono(wav: np.ndarray, orig_sr: int, new_sr: int) -> np.ndarray:
    if orig_sr == new_sr:
        return wav.astype(np.float32)
    g = gcd(orig_sr, new_sr)
    return resample_poly(wav.astype(np.float64), new_sr // g, orig_sr // g).astype(np.float32)


def fmt_srt_time(sec: float) -> str:
    ms = int(round(max(0.0, sec) * 1000))
    h, rem = divmod(ms, 3_600_000)
    m, rem = divmod(rem, 60_000)
    s, ms = divmod(rem, 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def fmt_ass_time(sec: float) -> str:
    cs = int(round(max(0.0, sec) * 100))
    h, rem = divmod(cs, 360_000)
    m, rem = divmod(rem, 6000)
    s, cs = divmod(rem, 100)
    return f"{h:d}:{m:02d}:{s:02d}.{cs:02d}"


def write_subtitles(entries: list[dict], srt_path: Path, ass_path: Path) -> None:
    srt_blocks = [
        f"{i}\n{fmt_srt_time(e['start'])} --> {fmt_srt_time(e['end'])}\n{e['text']}\n"
        for i, e in enumerate(entries, 1)
    ]
    srt_path.write_text("\n".join(srt_blocks), encoding="utf-8")

    ass_head = (
        "[Script Info]\nScriptType: v4.00+\nPlayResX: 1080\nPlayResY: 1920\n\n"
        "[V4+ Styles]\nFormat: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, "
        "Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding\n"
        "Style: Default,PingFang SC,44,&H00F2F4F8,&H000000FF,&H6610141C,&H00000000,0,0,0,0,100,100,1.5,0,1,2.0,0,2,80,80,210,1\n\n"
        "[Events]\nFormat: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n"
    )
    ass_lines = [
        f"Dialogue: 0,{fmt_ass_time(e['start'])},{fmt_ass_time(e['end'])},Default,,0,0,0,,{{\\fad(350,450)}}{e['text']}"
        for e in entries
    ]
    ass_path.write_text(ass_head + "\n".join(ass_lines) + "\n", encoding="utf-8")


def assemble_exact_timeline(
    rendered: list[tuple[Cue, np.ndarray, int]],
    target_seconds: float,
    out_dir: Path,
    lead_in_s: float = 1.5,
    tail_out_s: float = 2.0,
) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    target_samples = int(round(target_seconds * TARGET_SR))
    clips_48k = [(c, warm_voice_master(resample_mono(w, sr, TARGET_SR), TARGET_SR)) for c, w, sr in rendered]
    speech_total = sum(len(w) / TARGET_SR for _, w in clips_48k)
    min_gaps = sum(c.min_gap_s for c, _ in clips_48k)
    budget = target_seconds - lead_in_s - tail_out_s - speech_total - min_gaps
    if budget < -1e-3:
        raise ValueError(f"Target duration {target_seconds}s is shorter than speech ({speech_total:.2f}s) + min gaps ({min_gaps:.2f}s)")

    weight_sum = sum(max(0.0, c.gap_weight) for c, _ in clips_48k) or 1.0
    voice_mono = np.zeros(target_samples, dtype=np.float32)
    cursor = lead_in_s
    timeline, subs = [], []

    for cue, wav in clips_48k:
        start_i = int(round(cursor * TARGET_SR))
        end_i = min(target_samples, start_i + len(wav))
        voice_mono[start_i:end_i] += wav[: end_i - start_i]
        end_t = end_i / TARGET_SR
        extra_gap = budget * (max(0.0, cue.gap_weight) / weight_sum) if budget > 0 else 0.0
        gap_s = cue.min_gap_s + extra_gap
        timeline.append({
            "idx": cue.idx,
            "start_s": round(start_i / TARGET_SR, 3),
            "end_s": round(end_t, 3),
            "gap_after_s": round(gap_s, 3),
            "subtitle": cue.subtitle,
            "text": cue.text,
        })
        subs.append({"start": round(start_i / TARGET_SR, 3), "end": round(min(end_t + 0.6, target_seconds - 0.5), 3), "text": cue.subtitle})
        if cue.rest_subtitle and gap_s >= 6.0:
            subs.append({"start": round(end_t + 1.5, 3), "end": round(end_t + gap_s - 1.2, 3), "text": cue.rest_subtitle})
        cursor = end_t + gap_s

    delay = int(0.00035 * TARGET_SR)
    stereo = np.stack([voice_mono, np.concatenate([np.zeros(delay, dtype=np.float32), voice_mono[:-delay]]) * 0.99], axis=1)
    voice_path = out_dir / "voice_only_exact.wav"
    srt_path = out_dir / "subtitles.srt"
    ass_path = out_dir / "subtitles.ass"
    manifest_path = out_dir / "timeline_manifest.json"

    write_wav_pcm16(voice_path, stereo, TARGET_SR)
    write_subtitles(subs, srt_path, ass_path)
    manifest = {
        "target_seconds": target_seconds,
        "exact_samples": len(stereo),
        "sample_rate": TARGET_SR,
        "speech_total_s": round(speech_total, 3),
        "voice_wav": str(voice_path),
        "srt": str(srt_path),
        "ass": str(ass_path),
        "cues": timeline,
    }
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return manifest


def synthesize_with_mlx(cues: list[Cue], speaker: str, instruct: str, lines_dir: Path) -> list[tuple[Cue, np.ndarray, int]]:
    import mlx.core as mx
    from mlx_audio.tts.utils import load_model

    lines_dir.mkdir(parents=True, exist_ok=True)
    model = None
    out: list[tuple[Cue, np.ndarray, int]] = []
    for c in cues:
        cached = lines_dir / f"{c.idx:02d}.wav"
        if cached.is_file():
            w, sr = read_wav_mono_f32(cached)
            out.append((c, w, sr))
            continue
        if model is None:
            model = load_model(DEFAULT_MODEL)
        soft_max = max(7.8, len(c.text) * 0.50 + 1.8)
        best_w, best_sr = None, 24000
        for attempt in range(4):
            mx.random.seed(c.seed + attempt * 77)
            res = list(model.generate_custom_voice(
                text=c.text, speaker=speaker, language="Chinese", instruct=instruct,
                temperature=0.68, top_p=0.88, repetition_penalty=1.06, max_tokens=1400, verbose=False,
            ))
            sr = int(getattr(res[0], "sample_rate", 24000) or 24000)
            raw = np.concatenate([np.asarray(r.audio, dtype=np.float32).reshape(-1) for r in res])
            trimmed = trim_edges(raw, sr)
            if best_w is None or len(trimmed) / sr < len(best_w) / best_sr:
                best_w, best_sr = trimmed, sr
            if len(trimmed) / sr <= soft_max:
                break
        assert best_w is not None
        write_wav_pcm16(cached, best_w, best_sr)
        out.append((c, best_w, best_sr))
    return out


def run_self_test() -> int:
    with tempfile.TemporaryDirectory(prefix="mm-tts-selftest-") as tmp:
        t = np.linspace(0.0, 0.8, 24000, endpoint=False)
        fake_speech = (0.25 * np.sin(2 * np.pi * 220 * t) * np.hanning(len(t))).astype(np.float32)
        cues = [
            (Cue(1, "第一句引导", "轻轻闭上双眼。", 1.0, 1.0), fake_speech, 24000),
            (Cue(2, "第二句引导", "感受平稳呼吸。", 2.0, 1.0, rest_subtitle="保持安住"), fake_speech, 24000),
        ]
        manifest = assemble_exact_timeline(cues, 15.0, Path(tmp))
        assert manifest["exact_samples"] == 15 * TARGET_SR
        assert Path(manifest["srt"]).is_file() and Path(manifest["ass"]).is_file()
        print(json.dumps({"self_test": "passed", "exact_samples": manifest["exact_samples"], "cues": len(manifest["cues"])}))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cues", type=Path, help="Path to cues JSON list")
    parser.add_argument("--duration", type=float, default=60.0, help="Exact target duration in seconds")
    parser.add_argument("--speaker", default="vivian")
    parser.add_argument("--instruct", default=DEFAULT_INSTRUCT)
    parser.add_argument("--audition", help="Run 3 speaker/instruct auditions on a short sample string")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "output" / "voice_build")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()

    if args.self_test:
        return run_self_test()
    if args.audition:
        variants = [
            Cue(1, "serena_warm", args.audition, seed=42),
            Cue(2, "vivian_clear", args.audition, seed=42),
        ]
        for spk, cue in [("serena", variants[0]), ("vivian", variants[1])]:
            synthesize_with_mlx([cue], spk, args.instruct, args.out_dir / spk)
        print(json.dumps({"state": "completed", "audition_dir": str(args.out_dir)}, ensure_ascii=False))
        return 0
    if not args.cues or not args.cues.is_file():
        parser.error("Provide --cues, --audition, or --self-test")

    raw_cues = [Cue(**item) for item in json.loads(args.cues.read_text(encoding="utf-8"))]
    rendered = synthesize_with_mlx(raw_cues, args.speaker, args.instruct, args.out_dir / "lines")
    manifest = assemble_exact_timeline(rendered, args.duration, args.out_dir)
    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
