#!/usr/bin/env python3
"""Pentatonic stereo ambient bed synthesizer and automatic voiceover sidechain ducker."""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
import wave
from pathlib import Path

import numpy as np
from scipy.signal import butter, sosfiltfilt

TARGET_SR = 48000


def read_wav_stereo_f32(path: Path) -> tuple[np.ndarray, int]:
    with wave.open(str(path), "rb") as wf:
        sr = wf.getframerate()
        ch = wf.getnchannels()
        raw = np.frombuffer(wf.readframes(wf.getnframes()), dtype="<i2").astype(np.float32) / 32768.0
    arr = raw.reshape(-1, ch)
    if ch == 1:
        arr = np.repeat(arr, 2, axis=1)
    elif ch > 2:
        arr = arr[:, :2]
    return arr, sr


def write_wav_stereo_pcm16(path: Path, stereo: np.ndarray, sr: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pcm16 = np.rint(np.clip(stereo, -1.0, 1.0) * 32767.0).astype("<i2")
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm16.tobytes())


def synthesize_pentatonic_bed(duration_s: float, sr: int = TARGET_SR) -> np.ndarray:
    n = int(round(duration_s * sr))
    t = np.arange(n, dtype=np.float64) / sr
    left = np.zeros(n, dtype=np.float64)
    right = np.zeros(n, dtype=np.float64)
    voices = [
        (73.42, 0.13, 0.08, 0.014, 0.0, 0.0),
        (110.00, 0.14, -0.11, 0.019, 1.1, -0.12),
        (146.83, 0.18, 0.13, 0.023, 2.2, 0.10),
        (185.00, 0.11, -0.16, 0.017, 0.7, -0.28),
        (220.00, 0.12, 0.15, 0.021, 3.1, 0.26),
        (293.66, 0.075, 0.18, 0.016, 1.9, 0.32),
    ]
    swell = 0.84 + 0.16 * np.sin(2.0 * np.pi * (t / 12.5) - np.pi / 2.0)
    for freq, amp, detune, lfo_hz, ph, pan in voices:
        env = (0.50 + 0.50 * np.sin(2.0 * np.pi * lfo_hz * t + ph)) ** 1.4
        sig_l = np.sin(2.0 * np.pi * (freq + detune * 0.5) * t + ph) + 0.15 * np.sin(4.0 * np.pi * freq * t + ph)
        sig_r = np.sin(2.0 * np.pi * (freq - detune * 0.5) * t + ph * 1.13) + 0.15 * np.sin(4.0 * np.pi * freq * t + ph + 0.4)
        left += amp * np.sqrt(0.5 * (1.0 - pan)) * env * sig_l
        right += amp * np.sqrt(0.5 * (1.0 + pan)) * env * sig_r

    lp = butter(3, 980.0 / (sr * 0.5), btype="lowpass", output="sos")
    stereo = np.stack([sosfiltfilt(lp, left * swell), sosfiltfilt(lp, right * swell)], axis=1)
    rms = float(np.sqrt(np.mean(stereo**2))) + 1e-12
    stereo *= (10.0 ** (-28.5 / 20.0)) / rms

    fin = min(int(2.5 * sr), n // 4)
    fout = min(int(4.0 * sr), n // 4)
    if fin > 1:
        stereo[:fin] *= (0.5 * (1.0 - np.cos(np.pi * np.linspace(0.0, 1.0, fin))))[:, None]
    if fout > 1:
        stereo[-fout:] *= (0.5 * (1.0 + np.cos(np.pi * np.linspace(0.0, 1.0, fout))))[:, None]
    return stereo.astype(np.float32)


def build_duck_gain(voice_mono: np.ndarray, sr: int, duck_db: float = -4.2) -> np.ndarray:
    win = max(1, int(sr * 0.08))
    env = np.sqrt(np.convolve(voice_mono.astype(np.float64) ** 2, np.ones(win) / win, mode="same"))
    thresh = 10.0 ** (-42.0 / 20.0)
    active = np.clip((env - thresh) / max(10.0 ** (-24.0 / 20.0) - thresh, 1e-6), 0.0, 1.0)
    smooth_win = max(1, int(sr * 0.45))
    kernel = np.hanning(smooth_win)
    kernel /= kernel.sum()
    smooth = np.convolve(active, kernel, mode="same")
    min_gain = 10.0 ** (duck_db / 20.0)
    return (1.0 - smooth * (1.0 - min_gain)).astype(np.float32)


def mix_voice_and_bgm(voice_stereo: np.ndarray, bgm_stereo: np.ndarray, sr: int, duck_db: float) -> np.ndarray:
    n = len(voice_stereo)
    if len(bgm_stereo) < n:
        reps = (n // len(bgm_stereo)) + 1
        bgm_stereo = np.tile(bgm_stereo, (reps, 1))[:n]
    else:
        bgm_stereo = bgm_stereo[:n]
    duck = build_duck_gain(voice_stereo.mean(axis=1), sr, duck_db)
    mix = voice_stereo + bgm_stereo * duck[:, None]
    peak = float(np.max(np.abs(mix)))
    ceiling = 10.0 ** (-1.5 / 20.0)
    if peak > ceiling:
        mix *= ceiling / peak
    return mix.astype(np.float32)


def run_self_test() -> int:
    with tempfile.TemporaryDirectory(prefix="mm-duck-selftest-") as tmp:
        n = 6 * TARGET_SR
        voice = np.zeros((n, 2), dtype=np.float32)
        t = np.arange(2 * TARGET_SR) / TARGET_SR
        burst = (0.3 * np.sin(2 * np.pi * 240 * t)).astype(np.float32)
        voice[TARGET_SR : 3 * TARGET_SR, 0] = burst
        voice[TARGET_SR : 3 * TARGET_SR, 1] = burst
        bed = synthesize_pentatonic_bed(6.0, TARGET_SR)
        mixed = mix_voice_and_bgm(voice, bed, TARGET_SR, -4.5)
        out = Path(tmp) / "mix.wav"
        write_wav_stereo_pcm16(out, mixed, TARGET_SR)
        peak_db = round(20 * np.log10(float(np.max(np.abs(mixed))) + 1e-9), 2)
        assert out.is_file() and peak_db <= -1.45
        print(json.dumps({"self_test": "passed", "peak_dbfs": peak_db, "samples": len(mixed)}))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--voice", type=Path, help="48kHz voiceover WAV")
    parser.add_argument("--bgm", type=Path, help="Optional custom BGM WAV (synthesizes pentatonic bed if omitted)")
    parser.add_argument("--duck-db", type=float, default=-4.2)
    parser.add_argument("--out", type=Path, default=Path("./output/mix_master.wav"))
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()

    if args.self_test:
        return run_self_test()
    if not args.voice or not args.voice.is_file():
        parser.error("Provide --voice or --self-test")

    voice, sr = read_wav_stereo_f32(args.voice)
    bgm = read_wav_stereo_f32(args.bgm)[0] if args.bgm else synthesize_pentatonic_bed(len(voice) / sr, sr)
    mixed = mix_voice_and_bgm(voice, bgm, sr, args.duck_db)
    write_wav_stereo_pcm16(args.out, mixed, sr)
    print(json.dumps({"state": "completed", "out": str(args.out.resolve()), "samples": len(mixed), "sample_rate": sr}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
